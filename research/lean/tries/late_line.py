"""The likelihoods of the Lean file LateGumbel, worked out from their words
and held to the package on random rows, with the condition for a best answer
(gumbel_exists_start, gumbel_exists_late):

    PYTHONPATH=. python research/lean/tries/late_line.py
"""

import warnings

import numpy as np

import surpyval as sp
from surpyval.utils.no_maximum import NoFiniteMaximumError

rng = np.random.default_rng(20261230)
off, agree, answers = 0.0, 0, 0
warnings.simplefilter("ignore")


def gumbel_lik(rows, mu, sigma):
    """gumbelLik"""

    def log_surv(x):
        return -np.exp((x - mu) / sigma)

    total = 0.0
    for t, failed, a, n in rows:
        z = (t - mu) / sigma
        one = np.log(1 / sigma) + z - np.exp(z) if failed else log_surv(t)
        total += n * (one - (0.0 if a is None else log_surv(a)))
    return total


def moment(rows, k):
    """The integral of t^k over the time under watch"""
    return sum(n * (t ** (k + 1) - a ** (k + 1)) for t, _, a, n in rows) / (
        k + 1
    )


for rep in range(600):
    k = int(rng.integers(2, 8))
    t = np.round(rng.normal(0, 3, k), 2)
    late = rng.random(k) < (0, 0.5, 1)[rep % 3]
    a = np.where(late, np.round(t - rng.exponential(2, k) - 0.01, 3), -np.inf)
    failed = rng.random(k) < 0.6
    failed[0] = True
    n = rng.integers(1, 5, k)
    rows = [
        (float(t[i]), bool(failed[i]), float(a[i]) if late[i] else None, n[i])
        for i in range(k)
    ]
    g = np.average(t[failed], weights=n[failed])
    exists = g < t.max() - 1e-9  # (not all failures at the last age)
    if late.all():
        exists &= moment(rows, 1) / moment(rows, 0) < g
    running = np.where(failed, 0, 1)
    for law, data in (
        (sp.Gumbel, dict(x=t, c=running, n=n, tl=a)),
        (sp.GumbelLEV, dict(x=-t, c=-running, n=n, tr=-a)),
    ):
        answers += 1
        try:
            model = law.fit(**data)
        except NoFiniteMaximumError:
            agree += not exists
            continue
        agree += exists == (model.maximum != "no finite maximum")
        mu, sigma = rng.normal(0, 2), rng.uniform(1, 5)
        mine = gumbel_lik(rows, mu if law is sp.Gumbel else -mu, sigma)
        its = model.log_likelihood_at([mu, sigma])
        off = max(off, abs(mine - its) / abs(its))

print(f"gumbelLik and levLik {off:.1e}")
print(f"there is a best answer: {agree} of {answers} agree")
