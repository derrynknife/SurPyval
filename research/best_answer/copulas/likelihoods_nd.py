"""The likelihood of a row of several series in mpmath, from the definitions:
the generators differentiated by mpmath's own Taylor series, and the signed sum
over the censored series. It shares nothing with the package.

``row(name, seen, below, above, between, theta)``: ``seen`` the probabilities
of the series observed, ``below`` those of the left-censored, ``above`` of the
right-censored and ``between`` pairs, for the intervals.
"""

import functools
import itertools

import mpmath as mp

mp.mp.dps = 60


def psi(name, t, theta):
    if name == "Clayton":
        return mp.exp(-t) if theta == 0 else (1 + theta * t) ** (-1 / theta)
    if name == "Gumbel":
        return mp.exp(-(t ** (1 / theta)))
    if name == "Frank":
        if theta == 0:
            return mp.exp(-t)
        return -mp.log1p(mp.expm1(-theta) * mp.exp(-t)) / theta
    return 1 - (-mp.expm1(-t)) ** (1 / theta)


def inverse(name, u, theta):
    if theta == 0 and name in ("Clayton", "Frank"):
        return -mp.log(u)
    return {
        "Clayton": lambda: (u**-theta - 1) / theta,
        "Gumbel": lambda: (-mp.log(u)) ** theta,
        "Frank": lambda: -mp.log(mp.expm1(-theta * u) / mp.expm1(-theta)),
        "Joe": lambda: -mp.log1p(-((1 - u) ** theta)),
    }[name]()


def inverse_slope(name, u, theta):
    if theta == 0 and name in ("Clayton", "Frank"):
        return 1 / u
    return {
        "Clayton": lambda: u ** (-theta - 1),
        "Gumbel": lambda: theta * (-mp.log(u)) ** (theta - 1) / u,
        "Frank": lambda: -theta / mp.expm1(theta * u) * -1,
        "Joe": lambda: theta * (1 - u) ** (theta - 1) / (1 - (1 - u) ** theta),
    }[name]()


def slope(name, t, theta, k):
    """``|psi^(k)(t)|``: the ``k``-th coefficient of ``psi(t (1 + w))``, by
    power series arithmetic in ``w``."""
    if k == 0:
        return psi(name, t, theta)

    def mul(a, b):
        return [
            mp.fsum(a[i] * b[n - i] for i in range(n + 1))
            for n in range(k + 1)
        ]

    def power(a, r):
        # (sum a_n w^n)^r, a_0 != 0
        out = [a[0] ** r]
        for n in range(1, k + 1):
            out.append(
                mp.fsum(
                    (r * j - (n - j)) * a[j] * out[n - j]
                    for j in range(1, n + 1)
                )
                / (n * a[0])
            )
        return out

    def exponential(a):
        out = [mp.exp(a[0])]
        for n in range(1, k + 1):
            out.append(
                mp.fsum(j * a[j] * out[n - j] for j in range(1, n + 1)) / n
            )
        return out

    def logarithm(a):
        out = [mp.log(a[0])]
        for n in range(1, k + 1):
            s = mp.fsum(j * out[j] * a[n - j] for j in range(1, n))
            out.append((a[n] - s / n) / a[0])
        return out

    zero = [mp.mpf(0)] * (k + 1)
    line = list(zero)
    line[0], line[1] = t, t
    if theta == 0 and name in ("Clayton", "Frank"):
        out = exponential([-x for x in line])
    elif name == "Clayton":
        a = [theta * x for x in line]
        a[0] += 1
        out = power(a, -1 / theta)
    elif name == "Gumbel":
        out = exponential([-x for x in power(line, 1 / theta)])
    else:
        e = exponential([-x for x in line])
        if name == "Frank":
            a = [mp.expm1(-theta) * x for x in e]
            a[0] += 1
            out = [-x / theta for x in logarithm(a)]
        else:
            a = [-x for x in e]
            a[0] = -mp.expm1(-t)
            out = [-x for x in power(a, 1 / theta)]
    return abs(out[k]) * mp.factorial(k) / t**k


def row(name, seen, below, above, between, theta):
    theta = mp.mpf(theta)
    inv = functools.partial(inverse, name, theta=theta)
    seen, below, above = ([mp.mpf(u) for u in s] for s in (seen, below, above))
    between = [(mp.mpf(a), mp.mpf(b)) for a, b in between]
    start = mp.fsum(inv(u) for u in [*seen, *below])
    choices = [(mp.mpf(0), inv(u)) for u in above]
    choices += [(inv(b), inv(a)) for a, b in between]
    total = mp.mpf(0)
    for S in itertools.product((0, 1), repeat=len(choices)):
        t = start + mp.fsum(c[s] for c, s in zip(choices, S))
        if t == 0:
            total += 1  # (every series is free)
            continue
        total += (-1) ** sum(S) * slope(name, t, theta, len(seen))
    for u in seen:
        total *= abs(inverse_slope(name, u, theta))
    return total
