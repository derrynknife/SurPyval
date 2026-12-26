"""The example of `outside` in README.md, run on 40 random samples."""

import numpy as np

from surpyval import Weibull
from surpyval.utils import box_proof as bp
from surpyval.utils import enclosures as en


def weibull(x):
    lx, n = en.log(en.constant(x)), float(x.size)

    def terms(p):
        z = p[1] * (lx - p[0])
        return en.log(p[1]) + z - en.exp(z)

    at = bp.climb(terms, [np.log(np.mean(x)), 1.0], lower=[-np.inf, 0.01])
    low = float(bp.evaluate(terms, at, at).value.lo[0])
    k = int(np.argmax(x))
    f = (lx[k] - lx).sum()
    b0 = b1 = float(at[1])
    while True:
        b0 *= 0.7
        one = n * en.log(en.constant(b0)) - n
        if one.hi <= low:
            break
    while True:
        b1 *= 1.3
        two = n * en.log(en.constant(b1)) - b1 * f
        two = two + n * en.log(en.constant(n)) - n
        if f.lo * b1 >= n and two.hi <= low:
            break
    lo = [float(np.min(lx.lo)), b0]
    hi = [float(np.max(lx.hi)), b1]
    outside = max(float(one.hi), float(two.hi))
    return at, terms, bp.prove_maximum(terms, at, lo, hi, outside), outside, b1


if __name__ == "__main__":
    most = -np.inf
    for seed in range(40):
        rng = np.random.default_rng([8, seed])
        x = rng.weibull(np.exp(rng.normal(0, 0.7)), int(rng.integers(3, 40)))
        at, terms, found, outside, b1 = weibull(x)
        assert found.status == "proven" and found.only_one, (seed, found)
        m = Weibull.fit(x)
        np.testing.assert_allclose(
            [np.log(m.alpha), m.beta], at, rtol=1e-4, atol=1e-4
        )
        # The ceiling against the likelihood at shapes outside, any scale
        b = np.r_[b1 * np.exp(rng.exponential(1, 300)), b1 * 1.0001]
        a = np.log(np.max(x)) + rng.normal(0, 2, b.size) / b
        p = np.c_[a, b]
        most = max(most, np.max(bp.evaluate(terms, p, p).value.hi) - outside)
    print("40 proven; highest outside less its ceiling:", most)
