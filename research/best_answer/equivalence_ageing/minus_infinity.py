"""Every failure with two gaps and the same last one, 1, its shortest: the
likelihood of an exponential rate rises like R log|b| as b falls. In 60
digits, a Weibull life at the best of a grid of shapes, its best scale."""

import mpmath as mp

mp.mp.dps = 60
failed = [([3, 1], 1), ([5, 1], 1), ([9, 1], 1)]
running = [[2], [4]]


def age(gaps, b):
    return sum((mp.exp(b * g) - 1) / b for g in gaps)


def best(b):
    v = [age(g, b) for g, _ in failed]
    r = [age(g, b) for g in running]
    top = mp.mpf("-inf")
    for u in range(-60, 61):
        s = mp.exp(-b + mp.mpf(u) / 5)
        W = sum((x / v[0]) ** s for x in v + r)
        value = 3 * mp.log(s) + s * sum(mp.log(x / v[0]) for x in v)
        value += -3 * mp.log(W / 3) - 3
        value += sum(b * last - mp.log(x) for (_, last), x in zip(failed, v))
        top = max(top, value)
    return top


for b in (-5, -10, -20, -40, -80):
    print(b, mp.nstr(best(mp.mpf(b)), 8), "3 log|b| =", mp.nstr(3 * mp.log(-b), 6))
