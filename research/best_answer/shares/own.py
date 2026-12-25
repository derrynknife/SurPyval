"""The log-likelihood of a limited share and of zeros, written here from the formulas (nothing from the package): in numpy for a search, and in mpmath.

A sample is a list of rows (kind, y, y2, n) on the scale of z = a + b y; kinds: exact, run(ning), by (found failed by), int(erval), zero. share is p, or
1 - f0 with zeros."""
import mpmath as mp
import numpy as np
from scipy import special
LAWS = ("normal", "logistic", "smallest", "largest")
def cdf(law, z):
    if law == "normal": return special.ndtr(z)
    if law == "logistic": return special.expit(z)
    return -np.expm1(-np.exp(z)) if law == "smallest" else np.exp(-np.exp(-z))
def sf(law, z): return cdf({"smallest": "largest", "largest": "smallest"}.get(law, law), -z)
def logpdf(law, z):
    if law == "normal": return -z * z / 2 - np.log(2 * np.pi) / 2
    if law == "logistic": return special.log_expit(z) + special.log_expit(-z)
    return z - np.exp(z) if law == "smallest" else -z - np.exp(-z)
def value(law, rows, a, b, share, zeros):
    """At arrays a, b, share."""
    out = np.zeros(np.broadcast(a, b, share).shape)
    for kind, y, y2, n in rows:
        z = a + b * y
        if kind == "exact": out = out + n * (np.log(share) + np.log(b) + logpdf(law, z))
        elif kind == "int": lo, hi = cdf(law, z), cdf(law, a + b * y2); d = np.where(lo > .5, sf(law, z) - sf(law, a + b * y2), hi - lo); out = out + n * (np.log(share) + np.log(d))
        elif kind == "run": out = out + n * (np.log(share) + np.log(sf(law, z)) if zeros else np.log1p(-share * cdf(law, z)))
        elif kind == "by": out = out + n * (np.log1p(-share * sf(law, z)) if zeros else np.log(share) + np.log(cdf(law, z)))
        else: out = out + n * np.log1p(-share)
    return out
def mcdf(law, z):
    if law == "normal": return mp.ncdf(z)
    if law == "logistic": return 1 / (1 + mp.exp(-z))
    return -mp.expm1(-mp.exp(z)) if law == "smallest" else mp.exp(-mp.exp(-z))
def msf(law, z): return mcdf({"smallest": "largest", "largest": "smallest"}.get(law, law), -z)
def mpdf(law, z):
    if law == "normal": return mp.npdf(z)
    if law == "logistic": return mcdf(law, z) * msf(law, z)
    return mp.exp(z - mp.exp(z)) if law == "smallest" else mp.exp(-z - mp.exp(-z))
def exactly(law, rows, a, b, share, zeros, digits=60):
    """The same in so many digits; the arguments are taken as they are."""
    with mp.workdps(digits):
        a, b, s = mp.mpf(a), mp.mpf(b), mp.mpf(share); out = mp.mpf(0)
        for kind, y, y2, n in rows:
            z = a + b * mp.mpf(y); n = mp.mpf(n)
            if kind == "exact": t = s * b * mpdf(law, z)
            elif kind == "int":
                w = a + b * mp.mpf(y2); t = s * (mcdf(law, w) - mcdf(law, z) if z + w < 0 else msf(law, z) - msf(law, w))
            elif kind == "run": t = s * msf(law, z) if zeros else 1 - s * mcdf(law, z)
            elif kind == "by": t = 1 - s * msf(law, z) if zeros else s * mcdf(law, z)
            else: t = 1 - s
            if t <= 0: return -mp.inf
            out += n * mp.log(t)
        return out
def draw(rng, kinds=("exact", "run", "by", "int"), zeros=False, most=9):
    """A random sample with an exact failure, on y between -1.5 and 1.5, some on a grid so that ages tie."""
    rows = []; grid = rng.random() < .4
    def age(): v = rng.uniform(-1.5, 1.5); return round(v * 2) / 2 if grid else v
    for i in range(rng.integers(3, most)):
        k = "exact" if i == 0 else rng.choice(kinds); y, y2 = age(), age()
        if k == "int" and y == y2: y2 = y + .5
        rows.append((k, min(y, y2) if k == "int" else y, max(y, y2), int(rng.choice([1, 1, 2, 5, 20]))))
    if zeros: rows.append(("zero", 0., 0., int(rng.integers(1, 9))))
    return rows
