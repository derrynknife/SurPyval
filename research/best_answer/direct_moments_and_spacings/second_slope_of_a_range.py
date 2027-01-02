from mpmath import *

mp.dps = 30
fam = {
    "normal": (lambda w: -w * w / 2, lambda w: -w, lambda w: mpf(-1)),
    "logistic": (
        lambda w: w - 2 * log(1 + exp(w)),
        lambda w: 1 - 2 / (1 + exp(-w)),
        lambda w: -2 * exp(w) / (1 + exp(w)) ** 2,
    ),
    "gumbel": (lambda w: w - exp(w), lambda w: 1 - exp(w), lambda w: -exp(w)),
}
import random

random.seed(1)
for n, (h, h1, h2) in fam.items():
    for _ in range(4):
        p = mpf(random.uniform(-3, 2))
        q = p + mpf(random.choice([0.01, 0.5, 3]))
        dp, dq = mpf(random.uniform(-1, 1)), mpf(random.uniform(-1, 1))
        I = quad(lambda w: exp(h(w)), [p, q])
        A, B = exp(h(p)) / I, exp(h(q)) / I
        direct = (
            (-A * h1(p) - A * A) * dp**2
            + 2 * A * B * dp * dq
            + (B * h1(q) - B * B) * dq**2
        )
        r = lambda w: quad(lambda v: exp(h(v)), [p, w]) / I
        th = lambda w: (
            (1 - r(w)) * exp(h(p)) * dp + r(w) * exp(h(q)) * dq
        ) / exp(h(w))
        # theta' = (B dq - A dp) - h' theta   (from the formula)
        f = (
            lambda w: exp(h(w))
            / I
            * (((B * dq - A * dp) - h1(w) * th(w)) ** 2 - h2(w) * th(w) ** 2)
        )
        mp.dps = 15
        v = -quad(f, [p, (p + q) / 2, q])
        mp.dps = 30
        print(n, nstr(q - p, 2), nstr(direct, 8), nstr(v, 8))
