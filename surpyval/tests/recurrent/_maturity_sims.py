"""Simulated development tests for the maturity projections' coverage
checks (``test_maturity_projection.py`` and the calibration study
``calibration/test_coverage_maturity_projection.py``).

Each draws a finite but large population of modes (20,000), close to the
models' many-modes limit, each mode with its own fix-effectiveness factor
drawn from :data:`FACTORS` independently of its rate (mean 0.7), and
returns the test's data with the realised projected quantity of that
draw. The ``*_truth`` functions give the model's projected quantity, its
expected value over such tests, which the bounds are for.
"""

import numpy as np
from scipy import integrate

FACTORS = np.array([0.5, 0.7, 0.9])
MU = 0.7


def continuous_test(rng, k=20000, lam_b=0.2, beta=0.02, lam_a=0.02, end=300.0):
    """B modes with gamma rates (total ``lam_b``, scale ``beta``) and A
    failures at ``lam_a``, one system tested to ``end``: ``x``, ``modes``,
    ``c``, the factors of the B modes seen, the A-mode labels, and the
    realised intensity once the B modes seen are fixed."""
    rates = rng.gamma(lam_b / (k * beta), beta, k)
    counts = rng.poisson(rates * end)
    d = rng.choice(FACTORS, k)
    seen = np.flatnonzero(counts)
    x, modes = [], []
    for j in seen:
        x += list(rng.uniform(0, end, counts[j]))
        modes += [f"b{j}"] * int(counts[j])
    n_a = int(rng.poisson(lam_a * end))
    x += list(rng.uniform(0, end, n_a))
    a_modes = [f"a{i}" for i in range(n_a)]
    modes += a_modes
    x.append(end)
    modes.append(None)
    c = [0] * (len(x) - 1) + [1]
    fef = {f"b{j}": float(d[j]) for j in seen}
    realised = (
        lam_a
        + np.sum(rates[counts == 0])
        + np.sum((1 - d[seen]) * rates[seen])
    )
    return x, modes, c, fef, a_modes, float(realised)


def continuous_truth(lam_b=0.2, beta=0.02, lam_a=0.02, end=300.0):
    """The expected intensity once the B modes seen by ``end`` are fixed:
    ``lam_a + lam_b - MU lam_b beta end / (1 + beta end)``."""
    return lam_a + lam_b - MU * lam_b * beta * end / (1 + beta * end)


def discrete_test(rng, k=20000, n=30.0, c=0.5, trials=40):
    """Modes with beta chances (pseudo trials ``n``, total chance ``c``),
    ``trials`` one-shot trials: the failures and factors of the modes seen
    and the realised reliability once they are fixed."""
    a = c * n / k
    p = rng.beta(a, n - a, k)
    failed = rng.binomial(trials, p)
    d = rng.choice(FACTORS, k)
    seen = np.flatnonzero(failed)
    realised = np.prod(1 - p[failed == 0]) * np.prod(
        1 - (1 - d[seen]) * p[seen]
    )
    failures = {int(j): int(failed[j]) for j in seen}
    return failures, {int(j): float(d[j]) for j in seen}, float(realised)


def discrete_truth(n=30.0, c=0.5, trials=40):
    """The expected reliability once the modes seen are fixed, exact for
    the many-modes beta population: modes arrive as a Poisson process of
    chances with intensity ``c n (1 - p)^(n - 1) / p``, so the expected
    product over modes is ``exp(-integral of (1 - E[factor | p]))``."""

    def g(p):
        q = (1 - p) ** trials
        kept = q * (1 - p) + (1 - q) * (1 - (1 - MU) * p)
        return c * n * (1 - p) ** (n - 1) * (1 - kept) / p

    value, _ = integrate.quad(g, 0, 1, limit=200)
    return float(np.exp(-value))


# -- finite populations (the finite-k forms) ----------------------------------


def finite_continuous_test(
    rng, k=40, shape=0.25, beta=0.02, lam_a=0.02, end=300.0
):
    """``k`` B modes with gamma rates (``shape``, scale ``beta``), as
    :func:`continuous_test` otherwise."""
    rates = rng.gamma(shape, beta, k)
    counts = rng.poisson(rates * end)
    d = rng.choice(FACTORS, k)
    seen = np.flatnonzero(counts)
    x, modes = [], []
    for j in seen:
        x += list(rng.uniform(0, end, counts[j]))
        modes += [f"b{j}"] * int(counts[j])
    n_a = int(rng.poisson(lam_a * end))
    x += list(rng.uniform(0, end, n_a))
    a_modes = [f"a{i}" for i in range(n_a)]
    modes += a_modes
    x.append(end)
    modes.append(None)
    c = [0] * (len(x) - 1) + [1]
    fef = {f"b{j}": float(d[j]) for j in seen}
    realised = (
        lam_a
        + np.sum(rates[counts == 0])
        + np.sum((1 - d[seen]) * rates[seen])
    )
    return x, modes, c, fef, a_modes, float(realised)


def finite_continuous_truth(
    k=40, shape=0.25, beta=0.02, lam_a=0.02, end=300.0
):
    """The expected intensity once the B modes seen by ``end`` are fixed:
    ``lam_a + lam_b - MU (lam_b - h(end))``, ``h(t) = lam_b (1 + beta
    t)^-(shape + 1)``."""
    lam_b = k * shape * beta
    h = lam_b * (1 + beta * end) ** -(shape + 1)
    return lam_a + lam_b - MU * (lam_b - h)


def finite_discrete_test(rng, k=30, n=30.0, a=0.5, trials=40, stein=False):
    """``k`` modes with ``Beta(a, n - a)`` chances, as
    :func:`discrete_test` otherwise. With ``stein``, also the Stein
    projection the estimates are for (:func:`discrete_stein`), from the
    same draws."""
    p = rng.beta(a, n - a, k)
    failed = rng.binomial(trials, p)
    d = rng.choice(FACTORS, k)
    seen = np.flatnonzero(failed)
    realised = np.prod(1 - p[failed == 0]) * np.prod(
        1 - (1 - d[seen]) * p[seen]
    )
    failures = {int(j): int(failed[j]) for j in seen}
    out = failures, {int(j): float(d[j]) for j in seen}, float(realised)
    if stein:
        return out + (discrete_stein(p, failed, d, trials),)
    return out


def discrete_stein(p, failed, d, trials):
    """The discrete Stein projection with the population known
    (MIL-HDBK-00189A eqs. 7.8-2 to 7.8-7; MIL-HDBK-189C section 6.3.6.5):
    each chance shrunk, :math:`\\tilde p_i = \\theta \\hat p_i + (1 -
    \\theta) \\bar{\\hat p}`, by the factor that makes the expected sum of
    squared errors smallest given the chances ``p`` themselves, and
    :math:`\\tilde r = \\prod_{\\mathrm{seen}} [1 - (1 - d_i) \\tilde p_i]
    \\prod_{\\mathrm{not\\ seen}} (1 - \\tilde p_j)`. This is what the
    projections estimate from the counts alone (the handbook's "theoretical
    assessment")."""
    k = p.size
    var = float(np.var(p))  # divisor k, as in eq. 7.8-4
    mean = float(np.mean(p))
    theta = var / ((mean * (1 - mean) - var) / trials * (1 - 1 / k) + var)
    p_hat = failed / trials
    shrunk = theta * p_hat + (1 - theta) * p_hat.mean()
    seen = failed > 0
    return float(
        np.prod(1 - (1 - d[seen]) * shrunk[seen]) * np.prod(1 - shrunk[~seen])
    )


def finite_discrete_truth(k=30, n=30.0, a=0.5, trials=40):
    """The expected reliability once the modes seen are fixed: each of the
    ``k`` modes independently contributes ``E[(1 - p)^(T + 1) + (1 - (1 -
    p)^T)(1 - (1 - MU) p)]`` over its beta chance."""
    from scipy import special

    def kept(p):
        q = (1 - p) ** trials
        return q * (1 - p) + (1 - q) * (1 - (1 - MU) * p)

    # the beta density's powers as quad's algebraic weight
    value, _ = integrate.quad(
        kept, 0, 1, weight="alg", wvar=(a - 1, n - a - 1), limit=200
    )
    return float((value / special.beta(a, n - a)) ** k)
