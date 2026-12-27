"""What the pivotal bounds of a probability plot cover, by simulation.

    python pivot_checks.py

A 90% interval for the Weibull shape from surpyval's own simulated fits, on
data for which docs/proofs/other_measures.rst (Theorem 27) shows it to be exact
and on some for which it does not hold. Nothing here is a proof.
"""

import numpy as np

import surpyval as sp
from surpyval.univariate.parametric import _pivotal

# (the simulated fits are used for every round of a pattern, so there are many)
ROUNDS, SIMS = 4000, 39999


def pattern_of(model):
    """Which units of the sample, in order, were still running."""
    units = _pivotal._units(model)
    return units[0] if isinstance(units, tuple) else units


def by_risk(model):
    """The spread of standard samples drawn as progressive type II ones are:
    the hazard from one failure to the next is an exponential one over the
    units still on test."""
    pattern = pattern_of(model)
    design = _pivotal._design(model, _pivotal._FAMILIES["Weibull"])
    at = np.flatnonzero(pattern == 0)
    steps = np.random.default_rng(7).exponential(size=(SIMS, len(at)))
    z = np.log(np.cumsum(steps / (len(pattern) - at), axis=1))
    z = z[:, np.searchsorted(at, design.ranks)]
    z, y = z - z.mean(1, keepdims=True), design.y - design.y.mean()
    if design.rr == "y":
        return np.sum(z * z, 1) / (z @ y)
    return (z @ y) / np.sum(y * y)


def covers(data, **options):
    """Whether the interval has the true shape, 1, and the share that miss it
    on either side."""
    risk = options.pop("risk", False)
    rng = np.random.default_rng(options.pop("seed"))
    kept, low, high, used = {}, 0, 0, 0
    for _ in range(ROUNDS):
        x, c = data(rng)
        if np.sum(c == 0) < 2:
            continue
        used += 1
        model = sp.Weibull.fit(x, c=c, how="MPP", **options)
        key = tuple(pattern_of(model))
        if key not in kept:
            b = by_risk(model) if risk else _pivotal.pivots(model, SIMS, 7).b
            kept[key] = np.quantile(b, [0.05, 0.95])
        ends = kept[key]
        # B* = b_hat / b, and b = 1
        low += (1 / model.params[1]) > ends[1]
        high += (1 / model.params[1]) < ends[0]
    return used, round(1 - (low + high) / used, 3), low / used, high / used


def complete(rng):
    return rng.weibull(1.0, 10), np.zeros(10, int)


def type_2(rng):
    x = np.sort(rng.weibull(1.0, 10))
    return np.minimum(x, x[4]), (np.arange(10) > 4).astype(int)


def type_1(share):
    end = -np.log1p(-share)

    def data(rng):
        x = rng.weibull(1.0, 10)
        return np.minimum(x, end), (x > end).astype(int)

    return data


def progressive(rng):
    """Two of those left are taken away after each of the first 3 failures."""
    left, x, c = list(rng.weibull(1.0, 10)), [], []
    for i in range(4):
        at = min(left)
        left.remove(at)
        x, c = x + [at], c + [0]
        for _ in range(2 if i < 3 else 0):
            left.pop(rng.integers(len(left)))
            x, c = x + [at], c + [1]
    return np.array(x), np.array(c)


def at_random(rng):
    x, end = rng.weibull(1.0, 10), rng.weibull(1.0, 10)
    return np.minimum(x, end), (x > end).astype(int)


if __name__ == "__main__":
    print("units used, coverage of a 90% interval, misses below, above")
    for name, data, options in (
        ("complete, 10", complete, {}),
        (
            "complete, 10, rr=x, Benard",
            complete,
            dict(rr="x", heuristic="Benard"),
        ),
        ("type II, 5 of 10", type_2, {}),
        ("type II, on_d_is_0", type_2, dict(on_d_is_0=True)),
        ("type I at the median", type_1(0.5), {}),
        ("type I at the 25% point", type_1(0.25), {}),
        ("progressive type II, 4 of 10", progressive, {}),
        (
            "progressive, rr=x, Benard",
            progressive,
            dict(rr="x", heuristic="Benard"),
        ),
        (
            "progressive, drawn by the units on test",
            progressive,
            dict(risk=True),
        ),
        ("complete, drawn so", complete, dict(risk=True)),
        (
            "rounded to tenths",
            lambda r: (
                np.ceil(10 * r.weibull(1.0, 10)) / 10,
                np.zeros(10, int),
            ),
            {},
        ),
    ):
        print(name, *covers(data, seed=2026, **options), flush=True)
