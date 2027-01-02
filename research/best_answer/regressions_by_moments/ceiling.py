"""Can the data tell that a LogNormal by moments is held down by its ceiling,
sigma < sqrt(log N)?  Two signs, with two covariates and without:

- near:  sigma by moments over sqrt(log N);
- share: sigma by moments over the spread of the log ages about their fit.

Printed: the mean ratio of the estimate to the truth, and how often each sign
passes a line.  2,000 samples each; the seeds were set before any result."""

import numpy as np
from lognormal_loglogistic import TRUE, by_logs, by_means

NEAR, SHARE = (0.5, 0.55, 0.6, 0.65), (0.75, 0.7, 0.65, 0.6)
print(
    "covariates sigma   n  estimate/truth  near >", *NEAR, "  share <", *SHARE
)
for p in (0, 2):
    for sigma in (0.5, 1.0, 1.5, 2.0, 3.0):
        for n in (20, 60, 200, 1000):
            rng = np.random.default_rng([2423, 7, p, int(10 * sigma), n])
            out = []
            for _ in range(2000 if n < 1000 else 500):
                X = np.c_[np.ones(n), np.arange(n) % 2, rng.normal(size=n)]
                X = X[:, : p + 1]
                e = sigma * rng.normal(size=n)
                x = np.exp(X @ TRUE[: p + 1] + e)
                r = x * np.exp(-X @ by_means(X, x))
                s = np.sqrt(np.log1p(np.mean((r - 1) ** 2)))
                logs = np.std(np.log(x) - X @ by_logs(X, x))
                out.append((s / sigma, s / np.sqrt(np.log(n)), s / logs))
            a = np.array(out)
            print(
                f"{p:6} {sigma:8} {n:5} {a[:, 0].mean():8.2f}            ",
                *(f"{np.mean(a[:, 1] > q):5.3f}" for q in NEAR),
                "    ",
                *(f"{np.mean(a[:, 2] < q):5.3f}" for q in SHARE),
                flush=True,
            )
