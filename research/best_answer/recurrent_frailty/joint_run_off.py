"""JointFrailty with a log-normal frailty: data on which the best likelihood
only rises as the terminal shape runs off.

Write the frailty as exp(sigma z) on the recurrences and exp(tau z) on the
terminal event, z standard Normal: theta = sigma^2 and alpha = tau / sigma. In
(sigma, tau) nothing is missing at theta = 0: a frailty of the terminal event
alone is sigma = 0 with tau above 0, which (theta, alpha) reach only as
alpha = infinity. The likelihood's slope in sigma there is the sum of
(n - A) E[z | terminal age], which is 0 only by chance, so that a sigma on one
side of 0 is better. That limit is the best on exceptional data alone.

The terminal part has another. As kt -> infinity with tau = s kt its age tends
to exp(mu - s z): log-normal, and z is known from it. Where every unit ends in
the terminal event, at ages nearer a log-normal than any Weibull with a finite
frailty, the likelihood rises towards that limit B."""

import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

warnings.simplefilter("ignore")
m = 24
rng = np.random.default_rng(1)
z = rng.permutation(norm.ppf((np.arange(m) + 0.5) / m))
end = np.exp(4.0 - 0.5 * z)  # log-normal ages, exactly
n = np.round(3.0 * (end / end.mean()) * np.exp(0.5 * z)).astype(int)
t = np.concatenate([np.arange(1, k + 1) / (k + 1) * x for k, x in zip(n, end)])
g = np.linspace(-9, 9, 1201)


def recurrent(er, kr):
    return np.sum(np.log(kr / er) + (kr - 1) * np.log(t / er)), (end / er) ** kr


def value(p, kt):
    """At a terminal shape kt; p = log er, log kr, mu, log s, sigma."""
    er, kr, mu, s, sigma = np.exp(p[0]), np.exp(p[1]), p[2], np.exp(p[3]), p[4]
    const, A = recurrent(er, kr)
    y = kt * (np.log(end) - mu)  # log B
    x = y[:, None] + kt * s * g  # the log of B e^(tau z)
    inner = (
        np.log(kt) - np.log(end)[:, None] + x - np.exp(x)
        + n[:, None] * sigma * g - A[:, None] * np.exp(sigma * g) - g**2 / 2
    )
    top = inner.max(axis=1)
    whole = np.log(np.exp(inner - top[:, None]).sum(axis=1) * (g[1] - g[0]))
    return const + np.sum(top + whole - 0.5 * np.log(2 * np.pi))


def limit(p):
    er, kr, mu, s, sigma = np.exp(p[0]), np.exp(p[1]), p[2], np.exp(p[3]), p[4]
    const, A = recurrent(er, kr)
    w = (mu - np.log(end)) / s
    return const + np.sum(
        norm.logpdf(w) - np.log(s * end) + n * sigma * w - A * np.exp(sigma * w)
    )


def best(f, start):
    for _ in range(3):
        r = minimize(lambda p: -f(p), start, method="Nelder-Mead",
                     options={"xatol": 1e-8, "fatol": 1e-11, "maxiter": 3000})
        start = r.x
    return -r.fun, r.x


B, p = best(limit, [np.log(20.0), 0.0, 4.0, np.log(0.5), 0.5])
print("limit B", B, "s, sigma", np.exp(p[3]), p[4])
q = p
for kt in (24.0, 16.0, 12.0, 8.0, 6.0, 4.0, 3.0, 2.0):
    v, q = best(lambda p: value(p, kt), q)
    print(f"kt {kt:5.1f} best {v:.6f} below B by {B - v:.6f}; theta {q[4]**2:.3f} alpha {kt * np.exp(q[3]) / q[4]:.2f}")

# What the package's fit says of them
from surpyval.recurrent import JointFrailty  # noqa: E402

x = np.concatenate(
    [np.r_[np.arange(1, k + 1) / (k + 1) * e, e] for k, e in zip(n, end)]
)
i = np.repeat(np.arange(m), n + 1)
c = np.concatenate([np.r_[np.zeros(k, int), 1] for k in n])
with warnings.catch_warnings(record=True) as said:
    warnings.simplefilter("always")
    model = JointFrailty.fit(
        x, i=i, c=c, terminal={k: 1 for k in range(m)}, family="lognormal"
    )
print(model.params, model.maximum, model.log_likelihood)
print([str(w.message)[:200] for w in said])
