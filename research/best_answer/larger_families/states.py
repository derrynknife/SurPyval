"""What the fits say on 300 samples a family. Usage: PREFIX PART (0 to 5),
which writes PREFIX.PART. Seeds are fixed by the sample's number. Run from the
repository's root; undecided.md has a list made with it."""

import json
import sys
import warnings

import numpy as np

import surpyval as sp


def sample(i):
    """Lives of sample ``i`` and their codes: failures alone, each unit
    followed for a time of its own, or all stopped at one age."""
    rng = np.random.default_rng([20261240, i])
    n = (5, 8, 12, 20, 35, 60)[i % 6]
    x = (
        rng.weibull(1.5, n) * 10,
        np.exp(rng.normal(2, 0.8, n)),
        rng.gamma(3, 2, n),
        5 + rng.weibull(1.5, n) * 10,
    )[i // 6 % 4]
    kind = i // 24 % 3
    if kind == 0:
        return x, np.zeros(n, int)
    end = rng.uniform(2, 25, n) if kind == 1 else np.quantile(x, 0.7)
    return np.minimum(x, end), (x > end).astype(int)


if __name__ == "__main__":
    part, out = int(sys.argv[2]), {}
    for i in range(50 * part, 50 * part + 50):
        x, c = sample(i)
        for dist in (sp.GeneralizedGamma, sp.ExpoWeibull):
            with warnings.catch_warnings(record=True) as said:
                warnings.simplefilter("always")
                try:
                    model = dist.fit(x, c=c)
                    got = [model.maximum, float(model.log_likelihood)]
                    got += [len(said), model.maximum_exists]
                except ValueError as refusal:
                    got = ["refused", str(refusal)[:60], 0, False]
            out[f"{dist.name} {i}"] = got
    with open(f"{sys.argv[1]}.{part}", "w") as file:
        json.dump(out, file)
