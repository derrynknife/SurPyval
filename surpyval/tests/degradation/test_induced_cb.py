"""The failure probability induced by a degradation path model and its
likelihood-ratio bound (#1729): ``DegradationModel.induced_ff`` and
``induced_cb``.

For a path linear in its parameters with ``theta ~ N(mu, Sigma)`` over the
units, ``F(t) = Phi(s (x(t)' mu - D_f) / sqrt(x(t)' Sigma x(t)))`` (Meeker
& Escobar 1998, section 13.5.1, eq. 13.6), at the maximum-likelihood fit
of the linear mixed model of the readings. Each is checked against an
independent computation: the readings' marginal likelihood written
densely (a multivariate normal for each unit, in the readings' own units,
with the design written out by hand), maximised freely for the estimate,
and under ``F(t) = end`` for the bound, where the deviance must be the
chi-squared critical value (Meeker & Escobar 1998, section 8.3.2).

``D_TOL``, the reference profile's tolerance at an end, is fixed before the
first run, as the joint model's (test_joint_bounds.py).
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import chi2, multivariate_normal, norm

from surpyval.degradation import DegradationAnalysis

THRESHOLD = 450.0
D_TOL = 1e-4
CRIT = float(chi2.ppf(0.95, 1))
#: The least eigenvalue of a covariance that ``multivariate_normal`` takes for
#: one that is not singular, as a share of its largest
_SINGULAR = 1e6 * np.finfo(float).eps


def _readings(seed, sd_a=3.0, quadratic=False):
    """Eight units read ten times: ``a + b t`` (``a + b t + c t^2`` with
    ``quadratic``, falling to its threshold) and normal noise."""
    rng = np.random.default_rng(seed)
    x = np.tile(np.arange(100.0, 1100.0, 100.0), 8)
    i = np.repeat(np.arange(8), 10)
    a = np.repeat(rng.normal(10.0, sd_a, 8), 10) if sd_a else 10.0
    b = np.repeat(rng.normal(0.3, 0.05, 8), 10)
    y = a + b * x
    if quadratic:
        c = np.repeat(rng.normal(2e-4, 5e-5, 8), 10)
        y = 1000.0 - y - c * x**2
    return x, y + rng.normal(0, 3.0, x.size), i


def _fit(readings, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return DegradationAnalysis.fit(*readings, **kw)


@pytest.fixture(scope="module")
def linear():
    data = _readings(1)
    return _fit(data, threshold=THRESHOLD), data


@pytest.fixture(scope="module")
def common_intercept():
    """No spread in the intercept: the maximum-likelihood Sigma is
    singular (a correlation of 1), on the edge of its range."""
    data = _readings(2, sd_a=0.0)
    return _fit(data, threshold=THRESHOLD), data


@pytest.fixture(scope="module")
def small_noise():
    """The linear readings with noise of sd 0.001."""
    rng = np.random.default_rng(1)
    x = np.tile(np.arange(100.0, 1100.0, 100.0), 8)
    i = np.repeat(np.arange(8), 10)
    a = np.repeat(rng.normal(10.0, 3.0, 8), 10)
    b = np.repeat(rng.normal(0.3, 0.05, 8), 10)
    data = (x, a + b * x + rng.normal(0, 0.001, x.size), i)
    return _fit(data, threshold=THRESHOLD), data


@pytest.fixture(scope="module")
def quadratic_falling():
    """A falling quadratic path: failure at or below the threshold."""
    data = _readings(3, quadratic=True)
    return _fit(data, threshold=400.0, path="quadratic"), data


class _Reference:
    """The marginal likelihood written densely, in the readings' units:
    ``y_i ~ N(X_i mu, X_i L L' X_i' + sigma^2 I)``, ``L`` lower triangular
    with a diagonal free in sign, searched on the scale ``scale``. The units
    that were read as often are worked out at once, with the slopes
    (``test_the_dense_likelihood_and_its_slopes`` holds both against SciPy's
    density)."""

    def __init__(self, data, threshold, side, design, scale):
        x, y, i = data
        self.X = [design(x[i == u]) for u in np.unique(i)]
        self.Y = [y[i == u] for u in np.unique(i)]
        self.threshold, self.side, self.design = threshold, side, design
        self.scale = np.asarray(scale, dtype=float)
        self.p = self.X[0].shape[1]
        self.tril = np.tril_indices(self.p)
        self.sizes = [
            (
                np.array([X for X in self.X if len(X) == k]),
                np.array([y for y in self.Y if len(y) == k]),
            )
            for k in sorted({len(X) for X in self.X})
        ]
        # starts: the unit vector, its negative, and the units' own
        # least-squares path coefficients (their mean and covariance, and
        # the residual variance), each on the search's scale
        start = np.r_[np.ones(self.p), np.eye(self.p)[self.tril], 0.0]
        betas = [
            np.linalg.lstsq(X, y, rcond=None)[0]
            for X, y in zip(self.X, self.Y)
        ]
        rss = sum(
            float(np.sum((y - X @ b) ** 2))
            for X, y, b in zip(self.X, self.Y, betas)
        )
        dof = sum(len(y) - self.p for y in self.Y)
        cov = np.cov(np.array(betas).T) + 1e-12 * np.eye(self.p)
        own = (
            np.r_[
                np.mean(betas, axis=0),
                np.linalg.cholesky(cov)[self.tril],
                0.5 * np.log(rss / dof if dof > 0 else 1.0),
            ]
            / self.scale
        )
        tried = [
            minimize(of, s0, method=m, jac=jac)
            for s0 in (start, -start, own)
            for of, m, jac in (
                (self.nll_and_slopes, "BFGS", True),
                (self.nll, "Nelder-Mead", None),
            )
        ]
        best = min(tried, key=lambda r: r.fun)
        # the two methods in turn until neither gains
        while True:
            again = minimize(
                self.nll_and_slopes, best.x, method="BFGS", jac=True
            )
            again = minimize(
                self.nll,
                min((again, best), key=lambda r: r.fun).x,
                method="Nelder-Mead",
                options={
                    "xatol": 1e-12,
                    "fatol": 1e-13,
                    "maxiter": 40_000,
                    "maxfev": 40_000,
                },
            )
            if not again.fun < best.fun - 1e-12:
                break
            best = again
        self.free = best

    def unpack(self, u):
        theta = u * self.scale
        L = np.zeros((self.p, self.p))
        L[self.tril] = theta[self.p : -1]
        return theta[: self.p], L @ L.T, np.exp(2.0 * theta[-1])

    def nll_and_slopes(self, u):
        """The negative log-likelihood at ``u``, and its slopes: with ``V`` a
        unit's covariance, ``r`` what is left of its mean and ``G = V^-1 -
        V^-1 r r' V^-1``, ``-X' V^-1 r`` in ``mu``, ``X' G X L`` in ``L`` and
        ``sigma^2 tr G`` in ``log sigma``."""
        mu, S, s2 = self.unpack(u)
        L = np.zeros((self.p, self.p))
        L[self.tril] = (u * self.scale)[self.p : -1]
        value, by_mu, by_L, by_noise = 0.0, 0.0, 0.0, 0.0
        for X, Y in self.sizes:
            V = X @ S @ X.transpose(0, 2, 1) + s2 * np.eye(X.shape[1])
            try:
                d, Q = np.linalg.eigh(V)
            except np.linalg.LinAlgError:
                return 1e10, np.zeros(u.size)
            # (what SciPy's density takes for a singular covariance)
            if not np.all(d > _SINGULAR * np.max(np.abs(d), 1)[:, None]):
                return 1e10, np.zeros(u.size)
            r = Y - X @ mu
            inverse = (Q / d[:, None, :]) @ Q.transpose(0, 2, 1)
            w = np.einsum("ijk,ik->ij", inverse, r)
            value += 0.5 * (
                Y.size * np.log(2 * np.pi) + np.sum(np.log(d)) + np.sum(r * w)
            )
            G = inverse - w[:, :, None] * w[:, None, :]
            by_mu = by_mu - np.einsum("ijk,ij->k", X, w)
            by_L = by_L + (X.transpose(0, 2, 1) @ G @ X).sum(axis=0) @ L
            by_noise += s2 * np.trace(G, axis1=1, axis2=2).sum()
        slopes = np.r_[by_mu, by_L[self.tril], by_noise] * self.scale
        return float(value), slopes

    def nll(self, u):
        return self.nll_and_slopes(u)[0]

    def z(self, u, t):
        mu, S, _ = self.unpack(u)
        a = self.design(np.array([t]))[0]
        return self.side * (a @ mu - self.threshold) / np.sqrt(a @ S @ a)

    def z_slopes(self, u, t):
        """The slopes of :meth:`z` in ``u``."""
        mu, S, _ = self.unpack(u)
        a = self.design(np.array([t]))[0]
        L = np.zeros((self.p, self.p))
        L[self.tril] = (u * self.scale)[self.p : -1]
        q = a @ S @ a
        by_L = -self.z(u, t) / q * np.outer(a, a @ L)
        by_mu = self.side * a / np.sqrt(q)
        return np.r_[by_mu, by_L[self.tril], 0.0] * self.scale

    def ff(self, t):
        return norm.cdf(self.z(self.free.x, t))

    def deviance(self, t, end):
        """Twice the log-likelihood lost under ``F(t) = end``: the best of
        two methods from the free maximum and two starts beside it."""
        target = norm.ppf(end)
        con = {
            "type": "eq",
            "fun": lambda u: self.z(u, t) - target,
            "jac": lambda u: self.z_slopes(u, t),
        }
        rng = np.random.default_rng(0)
        best = np.inf
        for k in range(3):
            start = self.free.x * (
                1.0 + (0.1 * rng.standard_normal(self.free.x.size) if k else 0)
            )
            for method, options in (
                ("SLSQP", {"ftol": 1e-15, "maxiter": 3000}),
                ("trust-constr", {"maxiter": 3000}),
            ):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    r = minimize(
                        self.nll_and_slopes,
                        start,
                        jac=True,
                        method=method,
                        constraints=[con],
                        options=options,
                    )
                if abs(self.z(r.x, t) - target) < 1e-7:
                    best = min(best, r.fun)
        return 2.0 * (best - self.free.fun)


def _linear_design(t):
    return np.column_stack([np.ones_like(t), t])


def _quadratic_design(t):
    return np.column_stack([np.ones_like(t), t, t**2])


_LINEAR_SCALE = (10.0, 0.3, 3.0, 0.01, 0.05, 1.0)
_QUADRATIC_SCALE = (1000.0, 0.3, 2e-4, 3.0, 0.01, 0.05, 1e-5, 1e-4, 1e-5, 1.0)


_REFERENCES: dict = {}


def _reference(name, request):
    """The fixture's model and its reference, built once a fixture."""
    if name not in _REFERENCES:
        _REFERENCES[name] = _build_reference(name, request)
    return _REFERENCES[name]


def _build_reference(name, request):
    model, data = request.getfixturevalue(name)
    if name == "quadratic_falling":
        ref = _Reference(
            data, 400.0, -1.0, _quadratic_design, _QUADRATIC_SCALE
        )
    else:
        ref = _Reference(data, THRESHOLD, 1.0, _linear_design, _LINEAR_SCALE)
    return model, ref


@pytest.mark.parametrize("name", ["linear", "quadratic_falling"])
def test_the_dense_likelihood_and_its_slopes(name, request):
    # the likelihood is the sum of SciPy's densities of the units, and its
    # slopes and those of z are the differences of the two
    _, ref = _reference(name, request)
    rng = np.random.default_rng(0)
    for spread in (0.05, 0.3):
        u = ref.free.x * (1 + spread * rng.standard_normal(ref.free.x.size))
        mu, S, s2 = ref.unpack(u)
        value, slopes = ref.nll_and_slopes(u)
        assert value == pytest.approx(
            -sum(
                multivariate_normal.logpdf(
                    y, X @ mu, X @ S @ X.T + s2 * np.eye(len(y))
                )
                for X, y in zip(ref.X, ref.Y)
            ),
            rel=1e-11,
        )
        for of, found in (
            (ref.nll, slopes),
            (lambda v: ref.z(v, 1200.0), ref.z_slopes(u, 1200.0)),
        ):
            for j, h in enumerate(1e-5 * np.maximum(np.abs(u), 1e-2)):
                step = h * np.eye(u.size)[j]
                by_hand = (of(u + step) - of(u - step)) / (2 * h)
                assert found[j] == pytest.approx(by_hand, rel=1e-4, abs=1e-4)


# -- the estimate --------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["linear", "common_intercept", "quadratic_falling"]
)
def test_the_estimate_is_the_closed_form_at_the_ml_fit(name, request):
    model, ref = _reference(name, request)
    t = 1200.0 if name != "quadratic_falling" else 900.0
    # on the probit scale, F = Phi(z), which keeps its digits in the tails
    z = norm.ppf(float(model.induced_ff(t)))
    assert z == pytest.approx(ref.z(ref.free.x, t), abs=1e-5)


# -- the bound against the independent profile ---------------------------


@pytest.mark.slow
# (each end a case: the reference's constrained search takes minutes an
# end, so the two ends run apart)
@pytest.mark.parametrize("side", ["lower", "upper"])
@pytest.mark.parametrize(
    "name, t",
    [
        ("linear", 1200.0),
        ("common_intercept", 1200.0),
        # failure at or below the threshold, three path parameters
        ("quadratic_falling", 900.0),
    ],
)
def test_each_end_is_where_the_profile_deviance_is_critical(
    name, t, side, request
):
    model, ref = _reference(name, request)
    lo, hi = model.induced_cb(t, on="ff")
    assert lo < float(model.induced_ff(t)) < hi
    end = {"lower": lo, "upper": hi}[side]
    assert ref.deviance(t, end) == pytest.approx(CRIT, abs=D_TOL)


# -- the bound's own rules -----------------------------------------------


def test_one_sided_and_survival_bounds_are_the_two_sided_ends(linear):
    model, _ = linear
    t = [1200.0, 1500.0]
    two = model.induced_cb(t, on="ff", alpha_ci=0.10)
    # chi-squared at 1 - 2 alpha: a one-sided bound at alpha is the end of
    # the two-sided one at 2 alpha
    lower = model.induced_cb(t, on="ff", alpha_ci=0.05, bound="lower")
    upper = model.induced_cb(t, on="ff", alpha_ci=0.05, bound="upper")
    np.testing.assert_allclose(lower, two[:, 0], rtol=1e-6)
    np.testing.assert_allclose(upper, two[:, 1], rtol=1e-6)
    sf = model.induced_cb(t, alpha_ci=0.10)
    np.testing.assert_allclose(sf, 1.0 - two[:, ::-1], rtol=1e-6)
    sf_lower = model.induced_cb(t, alpha_ci=0.05, bound="lower")
    np.testing.assert_allclose(sf_lower, 1.0 - upper, rtol=1e-6)


def test_the_bound_widens_with_the_level(linear):
    model, _ = linear
    narrow = model.induced_cb(1500.0, on="ff", alpha_ci=0.2)
    wide = model.induced_cb(1500.0, on="ff", alpha_ci=0.01)
    assert wide[0] < narrow[0] < float(model.induced_ff(1500.0))
    assert float(model.induced_ff(1500.0)) < narrow[1] < wide[1]


def test_a_time_outside_the_path_s_domain_is_nan():
    rng = np.random.default_rng(4)
    x = np.tile(np.arange(100.0, 1100.0, 100.0), 8)
    i = np.repeat(np.arange(8), 10)
    b = np.repeat(rng.normal(60.0, 8.0, 8), 10)
    y = 5.0 + b * np.log(x) + rng.normal(0, 3.0, x.size)
    model = _fit((x, y, i), threshold=450.0, path="logarithmic")
    assert np.isnan(model.induced_ff(0.0))
    assert np.isnan(model.induced_cb(0.0)).all()
    assert np.isfinite(model.induced_cb(1500.0)).all()


# -- refusals ------------------------------------------------------------


def test_a_path_not_linear_in_its_parameters_is_refused():
    rng = np.random.default_rng(5)
    x = np.tile(np.arange(100.0, 1100.0, 100.0), 8)
    i = np.repeat(np.arange(8), 10)
    b = np.repeat(rng.normal(0.5, 0.05, 8), 10)
    y = b * x**1.2 + rng.normal(0, 3.0, x.size)
    model = _fit((x, y, i), threshold=2000.0, path="power")
    for call in (model.induced_ff, model.induced_cb):
        with pytest.raises(ValueError, match="linear in its parameters") as e:
            call(1500.0)
        assert "induced_life()" in str(e.value)
        assert "Meeker & Escobar 1998" in str(e.value)


def test_a_model_fitted_with_stress_is_refused():
    rng = np.random.default_rng(6)
    x = np.tile(np.arange(100.0, 1100.0, 100.0), 8)
    i = np.repeat(np.arange(8), 10)
    Z = np.repeat([1.0, 2.0], 4)
    b = np.repeat(0.2 * Z + rng.normal(0.0, 0.03, 8), 10)
    y = 10.0 + b * x + rng.normal(0, 3.0, x.size)
    model = _fit((x, y, i), threshold=200.0, Z=np.repeat(Z, 10))
    with pytest.raises(ValueError, match="pools every stress") as e:
        model.induced_cb(1500.0)
    # what it names works: the life model's bound at a stress
    assert "cb(Z=...)" in str(e.value) and "links" in str(e.value)
    assert np.isfinite(model.cb(1500.0, Z=[1.0])).all()


def test_readings_with_no_noise_are_refused():
    x = np.tile(np.arange(100.0, 1100.0, 100.0), 8)
    i = np.repeat(np.arange(8), 10)
    b = np.repeat(np.linspace(0.25, 0.35, 8), 10)
    model = _fit((x, 10.0 + b * x, i), threshold=THRESHOLD)
    with pytest.raises(ValueError, match="measurement noise") as e:
        model.induced_ff(1500.0)
    # what was found (the noise against the readings, a number), why, and
    # what to do
    message = str(e.value)
    assert "of the readings' size" in message
    assert "cannot tell the noise variance from 0" in message
    assert "path_param_mean and path_param_cov" in message


@pytest.mark.parametrize("method", ["exact", "parametric_bootstrap"])
def test_the_other_kinds_of_bound_are_refused_by_name(method, linear):
    model, _ = linear
    with pytest.raises(ValueError, match="'method' must be one of") as e:
        model.induced_cb(1500.0, method=method)
    assert "method='lr'" in str(e.value)


def test_likelihood_is_the_default_and_its_aliases_are_taken(linear):
    model, _ = linear
    default = model.induced_cb(1500.0)
    for alias in ("lr", "likelihood-ratio", "profile"):
        np.testing.assert_array_equal(
            model.induced_cb(1500.0, method=alias), default
        )


# -- the Wald bound: the delta method by hand ----------------------------


def test_the_wald_bound_is_the_delta_method_by_hand(linear, request):
    # z = (a' mu - D_f) / sqrt(a' Sigma a) at the dense reference's
    # maximum; its standard error from the inverse of the Hessian of the
    # dense likelihood in the natural parameters (mu, Sigma's three
    # entries, sigma^2), by central differences, and the gradient of z
    # written out; the bound is Phi(z -+ 1.96 se)
    model, ref = _reference("linear", request)
    mu, S, s2 = ref.unpack(ref.free.x)
    nat = np.r_[mu, S[0, 0], S[1, 0], S[1, 1], s2]

    def nll(v):
        S = np.array([[v[2], v[3]], [v[3], v[4]]])
        return -sum(
            multivariate_normal.logpdf(
                y, X @ v[:2], X @ S @ X.T + v[5] * np.eye(len(y))
            )
            for X, y in zip(ref.X, ref.Y)
        )

    h = 1e-4 * np.abs(nat)
    H = np.empty((6, 6))
    for j in range(6):
        for k in range(6):
            ej, ek = np.eye(6)[j] * h[j], np.eye(6)[k] * h[k]
            H[j, k] = (
                nll(nat + ej + ek)
                - nll(nat + ej - ek)
                - nll(nat - ej + ek)
                + nll(nat - ej - ek)
            ) / (4 * h[j] * h[k])
    t = 1500.0
    a = np.array([1.0, t])
    q = a @ S @ a
    z = (a @ mu - THRESHOLD) / np.sqrt(q)
    grad = np.r_[
        a / np.sqrt(q), -z / (2 * q) * np.array([1.0, 2 * t, t * t]), 0.0
    ]
    se = np.sqrt(grad @ np.linalg.solve(H, grad))
    want = norm.cdf(z + np.array([-1.0, 1.0]) * norm.ppf(0.975) * se)
    got = model.induced_cb(t, on="ff", method="wald")
    np.testing.assert_allclose(norm.ppf(got), norm.ppf(want), rtol=1e-4)


def test_the_wald_bound_is_refused_on_the_edge(common_intercept):
    model, _ = common_intercept
    with pytest.raises(ValueError, match="singular") as e:
        model.induced_cb(1500.0, method="Wald")
    # (the method as it was given)
    assert "induced_cb(method='Wald')" in str(e.value)
    assert "Self & Liang" in str(e.value)
    assert "Use method='lr'" in str(e.value)
    assert np.isfinite(model.induced_cb(1500.0, method="lr")).all()


# -- the bootstrap: the resamples refitted by hand -----------------------


def test_the_bootstrap_is_the_percentile_of_the_units_refitted(linear):
    # 39 resamples: the two-sided 95% ends are the (39 + 1) 0.025 = 1st
    # and 39th smallest of the refits (Davison & Hinkley 1997, 5.2.2).
    # Each resample is the units drawn with replacement, by the engine's
    # stream (a generator seeded 11, eight units drawn at a time), and
    # fitted afresh by the public DegradationAnalysis.fit.
    model, (x, y, i) = linear
    t = np.array([1200.0, 1500.0])
    rng = np.random.default_rng(11)
    refits = []
    for _ in range(39):
        drawn = rng.integers(0, 8, size=8)
        rows = [np.flatnonzero(i == model.units[k]) for k in drawn]
        ids = np.concatenate([np.full(len(r), n) for n, r in enumerate(rows)])
        again = _fit(
            (x[np.concatenate(rows)], y[np.concatenate(rows)], ids),
            threshold=THRESHOLD,
        )
        refits.append(again.induced_ff(t))
    refits = np.array(refits)
    got = model.induced_cb(
        t, on="ff", method="bootstrap", n_boot=39, random_state=11
    )
    np.testing.assert_allclose(got[:, 0], refits.min(axis=0), rtol=1e-6)
    np.testing.assert_allclose(got[:, 1], refits.max(axis=0), rtol=1e-6)
    sf = model.induced_cb(t, method="bootstrap", n_boot=39, random_state=11)
    np.testing.assert_allclose(sf, 1.0 - got[:, ::-1], rtol=1e-12)


# -- agreement with the simulated induced life ---------------------------


def test_the_closed_form_is_the_simulation_where_no_path_comes_back(linear):
    # induced_life at the maximum-likelihood estimates: every slope is far
    # above 0 and every start far below the threshold, so first passage
    # by t is being past the threshold at t, and the two agree within the
    # simulation's error (4 standard errors of a proportion)
    import copy

    from surpyval.degradation._induced_lr import InducedFit

    model, _ = linear
    mu, Sigma, _ = InducedFit.of(model).estimates()
    assert norm.cdf(-mu[1] / np.sqrt(Sigma[1, 1])) < 1e-9
    assert norm.cdf((mu[0] - THRESHOLD) / np.sqrt(Sigma[0, 0])) < 1e-9
    at_ml = copy.copy(model)
    at_ml.path_param_mean, at_ml.path_param_cov = mu, Sigma
    n = 200_000
    t = np.array([1200.0, 1500.0, 1800.0])
    simulated = at_ml.induced_life(n_samples=n, random_state=0).ff(t)
    closed = model.induced_ff(t)
    error = 4.0 * np.sqrt(closed * (1.0 - closed) / n) + 1.0 / n
    assert np.all(np.abs(simulated - closed) <= error)


# -- edges of the data ---------------------------------------------------


def test_units_with_no_spread_give_ends_of_0_and_1_without_warning():
    # six units on one path: the ML Sigma is 0, F(t) a step at the
    # crossing, and the region takes in Sigma with no spread at t, where
    # F is 0 or 1 exactly (the search on arctan(z) reaches its end)
    rng = np.random.default_rng(2)
    x = np.tile(np.arange(100.0, 1100.0, 100.0), 6)
    i = np.repeat(np.arange(6), 10)
    model = _fit(
        (x, 10.0 + 0.3 * x + rng.normal(0, 3.0, x.size), i),
        threshold=THRESHOLD,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ends = model.induced_cb([1200.0, 1466.0, 2000.0], on="ff")
    # before the crossing: 0 exactly below, a finite (tiny) end above
    assert ends[0, 0] == 0.0 and 0.0 < ends[0, 1] < 1e-100
    # just before the fitted crossing (1466.7), both 0 and 1 are in the
    # region: with Sigma -> 0 the readings are one regression, and moving
    # its mean at t = 1466 up to the threshold costs a deviance of
    # (gap / se)^2 = (1.881 / 1.264)^2 = 2.21 < 3.84, the prediction's
    # standard error sqrt(sigma^2 a'(X'X)^-1 a), a = (1, 1466)
    np.testing.assert_array_equal(ends[1], [0.0, 1.0])
    # past it: 1 exactly on both sides
    np.testing.assert_array_equal(ends[2], [1.0, 1.0])


@pytest.fixture(scope="module")
def two_readings():
    """Forty units read twice each: no unit has more readings than path
    parameters, so the per-unit fits leave no residual (the moments'
    noise variance is 0), but the marginal likelihood has its maximum."""
    rng = np.random.default_rng(3)
    xs, ys, ids = [], [], []
    for u in range(40):
        t = np.sort(rng.uniform(100.0, 1000.0, 2))
        a, b = rng.normal(10.0, 5.0), rng.normal(0.3, 0.05)
        xs.append(t)
        ys.append(a + b * t + rng.normal(0, 3.0, 2))
        ids.append([u, u])
    data = tuple(np.concatenate(v) for v in (xs, ys, ids))
    return _fit(data, threshold=THRESHOLD), data


def test_two_readings_a_unit_have_the_ml_fit(two_readings, request):
    model, ref = _reference("two_readings", request)
    assert model.measurement_var == 0.0
    z = norm.ppf(float(model.induced_ff(1500.0)))
    assert z == pytest.approx(ref.z(ref.free.x, 1500.0), abs=1e-5)
    lo, hi = model.induced_cb(1500.0, on="ff")
    assert lo < float(model.induced_ff(1500.0)) < hi


def test_a_model_with_links_is_refused_naming_what_works():
    rng = np.random.default_rng(6)
    x = np.tile(np.arange(100.0, 1100.0, 100.0), 8)
    i = np.repeat(np.arange(8), 10)
    Z = np.repeat([1.0, 2.0], 4)
    b = np.repeat(0.2 * Z * np.exp(rng.normal(0.0, 0.1, 8)), 10)
    y = 10.0 + b * x + rng.normal(0, 3.0, x.size)
    model = _fit(
        (x, y, i), threshold=200.0, Z=np.repeat(Z, 10), links={"b": "log"}
    )
    with pytest.raises(ValueError, match="links or its clock") as e:
        model.induced_ff(1500.0)
    assert "induced_life(Z=...)" in str(e.value)
    life = model.induced_life(Z=[1.0], n_samples=2000, random_state=0)
    assert np.isfinite(life.ff(1500.0))


def test_the_wald_bound_with_a_negative_correlation_warns_nothing():
    # the log-Cholesky parameters' log is of the diagonal alone; the
    # conformance suite's linear readings have an interior fit with a
    # negative between-unit correlation
    from surpyval.tests.conformance.registry_fixtures import path_data

    d = path_data()
    model = _fit((d["x"], d["y"], d["i"]), threshold=150.0)
    t = 400.0
    from surpyval.degradation._induced_lr import InducedFit

    fit = InducedFit.of(model)
    _, Sigma, _ = fit.estimates()
    assert Sigma[0, 1] < 0 and not fit.on_boundary()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lo, hi = model.induced_cb(t, on="ff", method="wald")
    assert lo < float(model.induced_ff(t)) < hi


def test_the_bootstrap_is_refused_on_the_edge(common_intercept):
    model, _ = common_intercept
    with pytest.raises(ValueError, match="Andrews 2000") as e:
        model.induced_cb(1500.0, method="bootstrap", n_boot=5)
    assert "Use method='lr'" in str(e.value)


def test_a_noise_variance_of_0_at_the_maximum_is_a_fit():
    # four units read twice: no unit has more readings than path
    # parameters, so the likelihood is finite at a noise variance of 0,
    # and here its maximum is there. Then V_i = X_i Sigma X_i', and the
    # likelihood is that of the units' own path coefficients beta_i =
    # X_i^-1 y_i, normal N(mu, Sigma): its maximum is their mean and
    # their covariance with divisor 4 (a closed form)
    rng = np.random.default_rng(3)
    xs, ys, ids, betas = [], [], [], []
    for u in range(4):
        t = np.sort(rng.uniform(100.0, 1000.0, 2))
        a, b = rng.normal(10.0, 5.0), rng.normal(0.3, 0.05)
        y = a + b * t + rng.normal(0, 3.0, 2)
        xs.append(t)
        ys.append(y)
        ids.append([u, u])
        betas.append(np.linalg.solve(_linear_design(t), y))
    model = _fit(
        tuple(np.concatenate(v) for v in (xs, ys, ids)), threshold=THRESHOLD
    )
    mu = np.mean(betas, axis=0)
    Sigma = np.cov(np.array(betas).T, bias=True)
    a = np.array([1.0, 1500.0])
    z = (a @ mu - THRESHOLD) / np.sqrt(a @ Sigma @ a)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        estimate = float(model.induced_ff(1500.0))
    assert norm.ppf(estimate) == pytest.approx(z, abs=1e-6)
    # the fit is on the noise variance's edge, where the Wald and the
    # bootstrap bounds are refused
    from surpyval.degradation._induced_lr import InducedFit

    fit = InducedFit.of(model)
    assert fit.estimates()[2] < 1e-12 and fit.on_boundary()
    for method in ("wald", "bootstrap"):
        with pytest.raises(ValueError, match="noise variance is 0"):
            model.induced_cb(1500.0, method=method, n_boot=5)


def test_small_noise_is_noise(request):
    # noise of sd 0.001 on readings of about 300 is still noise: only
    # readings on each unit's path to rounding have a likelihood with no
    # maximum. Here V_i's condition number is about 1e9, so the dense
    # likelihood in doubles is good to about 1e-6, and two maxima can
    # differ by 1e-4 in z within that; judged in 50 digits, the fit's
    # estimate is at least as likely as the dense reference's maximum
    import mpmath as mp

    from surpyval.degradation._induced_lr import InducedFit

    model, ref = _reference("small_noise", request)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.induced_ff(1500.0)
    mp.mp.dps = 50

    def nll50(mu, S, s2):
        total = mp.mpf(0)
        for X, y in zip(ref.X, ref.Y):
            Xm = mp.matrix(X.tolist())
            V = Xm * mp.matrix(S.tolist()) * Xm.T + mp.mpf(s2) * mp.eye(len(y))
            r = mp.matrix(y.tolist()) - Xm * mp.matrix(mu.tolist())
            total += mp.log(mp.det(V)) + (r.T * mp.inverse(V) * r)[0]
        return total / 2

    fit = InducedFit.of(model)
    at_fit = nll50(*fit.estimates())
    assert at_fit <= nll50(*ref.unpack(ref.free.x))
    # and the code's own likelihood there is the 50-digit one (its
    # readings are centred and scaled by sd: the density's Jacobian n log
    # sd, and the 2 pi term the 50-digit sum leaves out)
    own = (
        fit.neg_ll_hat + fit.n * np.log(fit.sd) - fit.n * np.log(2 * np.pi) / 2
    )
    assert own == pytest.approx(float(at_fit), abs=1e-9)


def test_as_many_units_as_path_parameters_read_that_often_are_refused():
    # two units read twice: their path coefficients always lie on a line
    # (a proper subspace), so a singular Sigma through them takes the
    # likelihood without bound as the noise variance goes to 0
    # (two different paths, 10 + 0.3 t and 50 + 0.225 t)
    x = np.array([100.0, 900.0, 200.0, 800.0])
    y = np.array([40.0, 280.0, 95.0, 230.0])
    model = _fit((x, y, np.array([0, 0, 1, 1])), threshold=THRESHOLD)
    for call in (model.induced_ff, model.induced_cb):
        with pytest.raises(ValueError, match="proper subspace") as e:
            call(1500.0)
        assert "induced_life()" in str(e.value)


def test_a_second_maximum_is_not_the_fit():
    # a quadratic path, five units read three times (noise sd 0.001): the
    # likelihood has a local maximum with a singular Sigma and sigma^2 =
    # 15, 17 below the global one at sigma^2 = 1e-3 (found by an earlier
    # review); the fit starts from the units' own coefficients too, and
    # is the dense reference's
    x = np.array(
        [
            510.0220117514167,
            692.5560435855098,
            962.9890678485943,
            131.37723163333484,
            472.89709256377074,
            659.841249081059,
            312.15981808211166,
            357.2952877203966,
            965.7376087936395,
            618.9499552428839,
            648.9931539956176,
            901.4201394673524,
            312.04963215922976,
            577.3801132143687,
            640.7133894488543,
        ]
    )
    y = np.array(
        [
            247.6398133548135,
            334.6702267675376,
            482.7844733555243,
            36.69696657826087,
            190.20006876706842,
            294.7483890289024,
            102.89339429660463,
            118.50794337953711,
            388.78113997834555,
            315.4192476474757,
            330.7501285486593,
            470.27174056749953,
            99.623805181937,
            211.6447507320833,
            242.00906579202237,
        ]
    )
    i = np.repeat(np.arange(5), 3)
    model = _fit((x, y, i), threshold=THRESHOLD, path="quadratic")
    ref = _Reference(
        (x, y, i),
        THRESHOLD,
        1.0,
        _quadratic_design,
        (100.0, 0.3, 2e-4, 30.0, 0.1, 1e-4, 1e-4, 1e-4, 1e-7, 0.03),
    )
    # the fit's likelihood is the reference maximum's, to the package's
    # rounding (sqrt(eps) relative; along this ridge z moves 1e-5 within
    # 1e-9 of log-likelihood), and the local maximum's z (2.05 at 1200) is
    # far off
    from surpyval.degradation._induced_lr import InducedFit

    fit = InducedFit.of(model)
    own = fit.neg_ll_hat + fit.n * np.log(fit.sd)
    assert own == pytest.approx(ref.free.fun, abs=1e-8 * abs(ref.free.fun))
    z = norm.ppf(float(model.induced_ff(1200.0)))
    assert z == pytest.approx(ref.z(ref.free.x, 1200.0), abs=1e-3)


def test_the_origin_of_time_does_not_matter():
    # the design is whitened by its pooled QR factor: readings 1e7 later
    # give the same z, with no warning (unwhitened, 0.58 off, silently)
    rng = np.random.default_rng(2)
    i = np.repeat(np.arange(8), 10)
    t = rng.uniform(100.0, 1000.0, 80)
    a = np.repeat(rng.normal(10.0, 3.0, 8), 10)
    b = np.repeat(rng.normal(0.3, 0.05, 8), 10)
    y = a + b * t + rng.normal(0, 3.0, 80)
    z = []
    for t0 in (0.0, 1e7):
        model = _fit((t + t0, y, i), threshold=THRESHOLD)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            z.append(norm.ppf(float(model.induced_ff(1500.0 + t0))))
    assert z[1] == pytest.approx(z[0], abs=1e-6)


def test_a_resample_with_no_maximum_is_found():
    # the condition each bootstrap resample is checked by before its refit
    # (one with none is left out and counted): two distinct units read
    # twice have coefficients on a line, three need not
    from surpyval.degradation._induced_lr import no_maximum
    from surpyval.degradation.path_models import get_path_model

    path = get_path_model("linear")
    mean = np.array([10.0, 0.3])
    xs = [np.array([100.0, 900.0]), np.array([200.0, 800.0])]
    ys = [np.array([40.0, 280.0]), np.array([95.0, 230.0])]
    assert "proper subspace" in no_maximum(path, mean, xs, ys)
    # the same unit drawn twice: still two distinct
    assert no_maximum(path, mean, xs + xs[:1], ys + ys[:1]) is not None
    xs.append(np.array([300.0, 700.0]))
    ys.append(np.array([110.0, 220.0]))
    assert no_maximum(path, mean, xs, ys) is None


def test_the_best_of_several_maxima_is_the_fit():
    # a spline path's five units read four times: an independent
    # multistart of the dense likelihood (24 random starts, an earlier
    # review) found its maximum, 65.43523 in negative log-likelihood, from
    # 19 of them; two starts of the code's stopped at 65.69653, 0.26
    # short, where F(1200) is 0.163 against 0.0247
    from surpyval.degradation import SplinePath

    t = np.array(
        [
            118.93227826303014,
            511.860437624356,
            520.0917149828786,
            856.0633799710231,
            400.22324755756875,
            669.5323959432518,
            734.8785455001661,
            828.0321169444765,
            365.22418781321613,
            399.8080081704355,
            578.9544421607201,
            829.6951173731485,
            107.17182217096853,
            605.3103997048454,
            644.7468999151253,
            859.4721041414349,
            442.9623509426879,
            526.6500718078737,
            563.1189085465527,
            664.3331064724517,
        ]
    )
    y = np.array(
        [
            40.681287362737635,
            163.33684842479175,
            174.1803512782606,
            285.67706550109784,
            143.1832232240387,
            226.95694724538566,
            260.5217574825723,
            306.5333432480862,
            134.9283130261144,
            139.00993216376648,
            197.4101962177422,
            297.98012454798334,
            49.26653790084646,
            215.4796389901501,
            231.82175441848855,
            325.69924847593467,
            163.18057509423798,
            192.69592167481463,
            204.92171855932435,
            240.70519507487597,
        ]
    )
    i = np.repeat(np.arange(5), 4)
    path = SplinePath(knots=[500.0], boundary=(100.0, 1000.0))
    model = _fit((t, y, i), threshold=500.0, path=path)
    from surpyval.degradation._induced_lr import InducedFit

    mu, Sigma, s2 = InducedFit.of(model).estimates()
    # the dense likelihood at the fit (the spline's basis, the likelihood
    # written out)
    mean = np.asarray(model.path_param_mean, dtype=float)
    dense = -sum(
        multivariate_normal.logpdf(
            y[i == u],
            X @ mu,
            X @ Sigma @ X.T + s2 * np.eye(len(X)),
        )
        for u in range(5)
        for X in [np.asarray(model.path_model.jacobian(t[i == u], *mean))]
    )
    assert dense == pytest.approx(65.43523, abs=1e-5)
    assert float(model.induced_ff(1200.0)) == pytest.approx(0.0247, abs=1e-4)


def test_the_convergence_check_flags_a_point_off_the_maximum(linear):
    from surpyval.degradation._induced_lr import InducedFit

    model, _ = linear
    fit = InducedFit.of(model)
    assert fit.converged
    fit._assess(fit.theta + 1e-3)
    assert not fit.converged
    with pytest.warns(RuntimeWarning, match="stopped short of a maximum"):
        fit.warn_unconverged()


def test_each_bootstrap_resample_is_checked_for_a_maximum(linear, monkeypatch):
    # every resample is checked by no_maximum before its refit: told
    # that none has a maximum, every refit is left out, and said so
    from surpyval.degradation import _induced_lr

    model, _ = linear
    calls = []

    def told(*args):
        # the model's own check first (it has a maximum), then each
        # resample's
        calls.append(1)
        return None if len(calls) == 1 else "(told)"

    monkeypatch.setattr(_induced_lr, "no_maximum", told)
    with pytest.warns(UserWarning, match="12 of the 12"):
        ends = model.induced_cb(
            1500.0, method="bootstrap", n_boot=12, random_state=0
        )
    assert np.isnan(ends).all()


def test_the_units_of_time_do_not_matter():
    # hours to seconds, and a shift: the same F (a rising quadratic path,
    # and the linear readings) and the same Wald bound (the linear
    # readings' fit, inside Sigma's range)
    rng = np.random.default_rng(5)
    i = np.repeat(np.arange(8), 10)
    t = rng.uniform(100.0, 1000.0, 80)
    a = np.repeat(rng.normal(10.0, 3.0, 8), 10)
    b = np.repeat(rng.normal(0.3, 0.05, 8), 10)
    c = np.repeat(rng.normal(1e-4, 2e-5, 8), 10)
    noise = rng.normal(0, 3.0, 80)
    for path, y, wald in (
        ("quadratic", a + b * t + c * t**2 + noise, False),
        ("linear", a + b * t + noise, True),
    ):
        out = []
        for scale, t0 in ((1.0, 0.0), (3600.0, 0.0), (1.0, 1e5)):
            model = _fit(
                ((t + t0) * scale, y, i), threshold=THRESHOLD, path=path
            )
            at = (1100.0 + t0) * scale
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                z = [norm.ppf(float(model.induced_ff(at)))]
                if wald:
                    z += list(
                        norm.ppf(model.induced_cb(at, on="ff", method="wald"))
                    )
            out.append(np.array(z))
        np.testing.assert_allclose(out[1], out[0], atol=1e-6)
        np.testing.assert_allclose(out[2], out[0], atol=1e-6)


# -- the BCa interval of the bootstrap -------------------------------------
def test_the_bca_interval_is_the_textbook_one_of_the_units_refitted(linear):
    # Efron's BCa interval (_helpers.textbook_bca), from the analysis
    # refitted here to the engine's resamples of the units (a generator
    # seeded 11, eight units at a time) and to the units with each left
    # out, by the public DegradationAnalysis.fit, is method="bca"'s.
    from surpyval.tests._helpers import textbook_bca

    model, (x, y, i) = linear
    t = 1500.0

    def refit(units):
        rows = [np.flatnonzero(i == u) for u in units]
        ids = np.concatenate([np.full(len(r), n) for n, r in enumerate(rows)])
        every = np.concatenate(rows)
        again = _fit((x[every], y[every], ids), threshold=THRESHOLD)
        return float(np.ravel(again.induced_ff(t))[0])

    rng = np.random.default_rng(11)
    draws = [refit(model.units[rng.integers(0, 8, size=8)]) for _ in range(99)]
    jack = [refit(np.delete(model.units, k)) for k in range(8)]
    estimate = float(np.ravel(model.induced_ff(t))[0])
    for side in ("two-sided", "lower", "upper"):
        got = model.induced_cb(
            t, on="ff", bound=side, method="bca", n_boot=99, random_state=11
        )
        np.testing.assert_allclose(
            np.ravel(got),
            np.ravel(textbook_bca(draws, estimate, jack, bound=side)),
            rtol=1e-6,
        )
    sf = model.induced_cb(t, method="bca", n_boot=99, random_state=11)
    np.testing.assert_allclose(
        np.ravel(sf),
        1.0 - textbook_bca(draws, estimate, jack)[::-1],
        rtol=1e-6,
    )


def test_the_bca_interval_is_refused_on_the_edge(common_intercept):
    model, _ = common_intercept
    with pytest.raises(ValueError, match="Andrews 2000") as e:
        model.induced_cb(1500.0, method="bca", n_boot=5)
    assert "Use method='lr'" in str(e.value)
