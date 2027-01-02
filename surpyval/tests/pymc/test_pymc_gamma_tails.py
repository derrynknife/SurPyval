"""The Gamma's and GeneralizedGamma's pytensor likelihoods far in a tail,
where the incomplete gamma functions round to 0: the log of one was -inf, or
NaN beside another such, and every slope with it (#2399). In the pytensor of
PyMC 5 the slopes in the shape were wrong long before that."""

import numpy as np
import pytest
from scipy.special import gammaln

import surpyval as sp

pt = pytest.importorskip("pytensor.tensor")
pytensor = pytest.importorskip("pytensor")

from surpyval.pymc import (  # noqa: E402
    log_likelihood,
    mixture_log_likelihood,
)
from surpyval.pymc._logp import FAMILIES  # noqa: E402

INF = np.inf

# (family, parameters, row, log-likelihood and its slopes): each row ``(xl,
# xr, c, tl, tr)``, worked out with 80 digits (mpmath)
ROWS = [
    (
        "Gamma",
        (4.0, 0.8),
        (1000.0, INF, 1, -INF, INF),
        [-781.7341719483392, 5.4297471822610754, -996.2546933373751],
    ),
    (
        "Gamma",
        (4.0, 0.8),
        (1010.0, INF, 1, 1000.0, INF),
        [-7.9701861821619655, 0.009937893098994972, -9.999953474303348],
    ),
    (
        "Gamma",
        (4.0, 0.8),
        (1010.0, 1010.0, 0, 1000.0, INF),
        [-8.197044896639877, 0.008697207828219861, -8.745306662624882],
    ),
    (
        "Gamma",
        (4.0, 0.8),
        (1000.0, 1000.5, -1, 1000.0, INF),
        [-1.112685156356996, -0.0010197209981863842, 1.0212537383142197],
    ),
    (
        "Gamma",
        (400.0, 80.0),
        (24.25, INF, 1, 24.0, INF),
        [-15.867944293503697, 0.010354273894060543, -0.24995759599352932],
    ),
    (
        "Gamma",
        (0.5, 1.0),
        (900.0, INF, 1, -INF, INF),
        [-903.9741171106439, 8.76701405440932, -900.4994459813435],
    ),
    (
        "Gamma",
        (400.0, 80.0),
        (-INF, 0.5, -1, -INF, INF),
        [-564.8438633735894, -2.3041106449867317, 4.501384194956559],
    ),
    (
        "Gamma",
        (400.0, 80.0),
        (-INF, 0.02, -1, -INF, 0.03),
        [-161.3880482062108, -0.4054600833866246, 0.009974812956668126],
    ),
    (
        "Gamma",
        (4.0, 0.8),
        (-INF, 1e-80, -1, -INF, INF),
        [-740.8978577936994, -185.93606865926967, 5.0],
    ),
    (
        "Gamma",
        (4.0, 0.8),
        (3.0, 7.0, 2, 1.0, INF),
        [-0.5217360934936944, 0.04160358684327161, 0.2607573901008191],
    ),
    (
        "Gamma",
        (4.0, 0.8),
        (5.0, 5.0, 0, -INF, INF),
        [-1.856019937182593, 0.1301766926880902, 0.0],
    ),
    (
        "GeneralizedGamma",
        (1.6, 0.1, 0.5),
        (60.0, INF, 1, -INF, INF),
        [
            -1043383.175533049,
            5217099.789154233,
            130132444.8964693,
            -21853010.77837787,
        ],
    ),
    (
        "GeneralizedGamma",
        (1.6, 0.1, 0.5),
        (24.5, INF, 1, 24.0, INF),
        [
            -1160.0258184103923,
            5801.675263506645,
            103762.22467407376,
            -16112.754120240732,
        ],
    ),
    (
        "GeneralizedGamma",
        (1.6, 0.1, -0.5),
        (-INF, 0.5, -1, -INF, INF),
        [
            -381525.8580021562,
            -1907798.1117460178,
            43748618.61027968,
            7223670.767302583,
        ],
    ),
    (
        "GeneralizedGamma",
        (1.6, 0.3, 0.5),
        (5.0, 5.0, 0, 2.0, INF),
        [
            -1.3330052745728902,
            0.035124093242529464,
            -3.116684069231127,
            -0.039054836484716894,
        ],
    ),
]


@pytest.mark.parametrize("name", ["Gamma", "GeneralizedGamma"])
def test_rows_far_in_a_tail_2399(name):
    # all in one graph, each row with parameters of its own
    rows = [r[1:] for r in ROWS if r[0] == name]
    if name == "GeneralizedGamma":
        # (without windows, which take pytensor minutes to compile)
        rows = [r for r in rows if r[1][3:] == (-INF, INF)]
    params = np.array([r[0] for r in rows])
    x, c, tl, tr = [], [], [], []
    for _, (low, high, code, opens, closes), _ in rows:
        x.append([low, high] if code == 2 else high if code == -1 else low)
        c.append(code)
        tl.append(opens)
        tr.append(closes)
    dist = getattr(sp, name)
    given = [pt.dvector() for _ in dist.parameter_names]
    windows = {}
    if np.any(np.isfinite([*tl, *tr])):
        windows = dict(tl=tl, tr=tr)
    term = log_likelihood(
        dist, x=x, c=c, **windows, **dict(zip(dist.parameter_names, given))
    )
    out = pytensor.function(given, [term, *pytensor.grad(term, given)])
    value, *slopes = out(*params.T)
    right = np.array([r[2] for r in rows])
    assert float(value) == pytest.approx(right[:, 0].sum(), rel=1e-11)
    np.testing.assert_allclose(
        np.column_stack(slopes), right[:, 1:], rtol=1e-8, atol=1e-13
    )


def _tails(name):
    """``(log S, its slopes, log F, its slopes)`` at vectors."""
    family = FAMILIES[name]
    given = [pt.dvector() for _ in range(3 if name == "Gamma" else 4)]
    out = []
    for log in (family.log_sf, family.log_ff):
        value = log(pt, *given)
        out += [value, *pytensor.grad(pt.sum(value), given[1:])]
    return pytensor.function(given, out)


# (each age, on either side of the mode, one whose tail the family works out
# as a log at once: about exp(-20), exp(-40) and exp(-300))
SHAPE_SLOPES = [
    (0.5, 23.0, 0, 5.139946454902884),
    (0.5, 310.0, 0, 7.7032926620736),
    (4.0, 38.0, 0, 2.4091469788387174),
    (4.0, 62.0, 0, 2.8876612520610627),
    (4.0, 0.0099, 1, -6.121734604334507),
    (4.0, 1e-32, 1, -75.18884064424127),
    (20.0, 63.0, 0, 1.1944628971852542),
    (20.0, 90.0, 0, 1.543080294050887),
    (20.0, 1.1, 1, -2.9278260757761947),
    (20.0, 2.2e-06, 1, -16.047577194830815),
    (100.0, 178.0, 0, 0.5937729595606814),
    (100.0, 220.0, 0, 0.8015593165043778),
    (100.0, 30.0, 1, -1.2130837585442844),
    (100.0, 1.9, 1, -3.9684976858964487),
    (400.0, 541.0, 0, 0.3099526013701407),
    (400.0, 610.0, 0, 0.42788260338758866),
    (400.0, 280.0, 1, -0.3634644477386054),
    (400.0, 85.0, 1, -1.550731982596682),
]


def test_the_slope_in_the_shape_2426():
    shapes, y, lower, right = np.array(SHAPE_SLOPES).T
    _, sf_by_shape, _, _, ff_by_shape, _ = _tails("Gamma")(
        y, shapes, np.ones(y.size)
    )
    found = np.where(lower == 1, ff_by_shape, sf_by_shape)
    np.testing.assert_allclose(found, right, rtol=1e-9)


@pytest.mark.parametrize("first", [True, False])
def test_the_two_ways_meet_2399(first):
    # an ordinary age, each side of where the log is worked out as one, and
    # (second) of where the probability is a double at all
    shapes = np.repeat([0.5, 4.0, 400.0, 1e4], 60)
    start = [17.4, 28.2, 520.0, 10_551.0]
    width = np.repeat([0.07, 0.07, 0.01, 0.001], 60)
    if not first:
        start, width = [600.0, 620.0, 1540.0, 14_000.0], 0.07
    y = np.repeat(start, 60) * (1 + width * np.tile(np.linspace(-1, 1, 60), 4))
    log_s, by_shape, by_rate, log_f, _, ff_by_rate = _tails("Gamma")(
        y, shapes, np.ones(y.size)
    )
    assert np.all(np.isfinite([log_s, by_shape, by_rate, log_f, ff_by_rate]))
    for values in (log_s, by_rate):
        for one in values.reshape(4, 60):
            # smooth: no step where the way changes
            bend = np.diff(one, 3)
            assert np.max(np.abs(bend)) < 1e-4 * np.ptp(one)
    density = -y + (shapes - 1) * np.log(y) - gammaln(shapes)
    np.testing.assert_allclose(by_rate, -y * np.exp(density - log_s), 1e-9)
    # (below the least normal double, where it goes to 0, it has few digits)
    np.testing.assert_allclose(
        ff_by_rate, y * np.exp(density - log_f), 1e-9, atol=1e-307
    )


def test_a_mixture_with_a_row_in_the_tail_of_both_2399():
    x, c = [2.0, 5.0, 7.0, 1010.0], [0, 0, 1, 1]
    alpha, beta = pt.dvector("alpha"), pt.dvector("beta")
    term = mixture_log_likelihood(
        sp.Gamma,
        x=x,
        c=c,
        weights=np.array([0.5, 0.5]),
        alpha=alpha,
        beta=beta,
        m=2,
    )
    got = pytensor.function(
        [alpha, beta], [term, *pytensor.grad(term, [alpha, beta])]
    )(np.array([4.0, 4.0]), np.array([0.8, 0.8]))
    # two components that are one
    one = [pt.dscalar(), pt.dscalar()]
    term = log_likelihood(sp.Gamma, x=x, c=c, alpha=one[0], beta=one[1])
    own = pytensor.function(one, [term, *pytensor.grad(term, one)])(4.0, 0.8)
    for found, right in zip(got, own):
        assert np.sum(found) == pytest.approx(float(right), rel=1e-11)


def test_the_slopes_inside_a_model_2426():
    # PyMC 5 takes pytensor's disconnected_grad off before it differentiates
    # a model, so that what is right by pytensor.grad can be wrong there.
    # (Not the GeneralizedGamma, whose model takes minutes to compile.)
    pm = pytest.importorskip("pymc")
    x = [9.72, 9.81, 9.9, 9.97, 10.02, 10.09, 10.1, 10.1, 9.7]
    c = [0, 0, 0, 0, 0, 0, 1, 1, -1]
    with pm.Model() as model:
        shape = pm.LogNormal("shape", np.log(1000), 1.5)
        mean = pm.LogNormal("mean", np.log(10), 1.0)
        term = log_likelihood(
            sp.Gamma, x=x, c=c, alpha=shape, beta=shape / mean
        )
        pm.Potential("lives", term)
    of = model.logp_dlogp_function(ravel_inputs=True)
    of.set_extra_values({})
    for shape in (0.5, 4.0, 30.0, 300.0, 2000.0, 20_000.0):
        for mean in (6.0, 9.9, 10.1, 15.0):
            at = np.log([shape, mean])
            slopes = of(at)[1]
            for k, step in enumerate(1e-4 * np.eye(2)):
                f = [of(at + m * step)[0] for m in (-2, -1, 1, 2)]
                right = (f[0] - 8 * f[1] + 8 * f[2] - f[3]) / 12e-4
                assert slopes[k] == pytest.approx(right, rel=1e-5, abs=1e-5)


@pytest.mark.parametrize(
    "x, c, alpha",
    [
        ([5.0, 60.0], [1, 1], 4.0),
        # the far row alone beside failures: nothing else to refuse for it
        ([8.0, 9.0, 10.0, 11.0, 60.0], [0, 0, 0, 0, 1], 4.0),
        ([8.0, 9.0, 10.0, 11.0, 0.01], [0, 0, 0, 0, -1], 8.0),
    ],
)
def test_no_second_derivative_is_wrong_without_a_word_2426(x, c, alpha):
    # (they are refused, or NaN; the slopes above are given as they are)
    a, b = pt.dscalars("a", "b")
    term = log_likelihood(sp.Gamma, x=x, c=c, alpha=a, beta=b)
    for by in (a, b):
        try:
            second = pytensor.grad(pytensor.grad(term, by), a)
            value = pytensor.function([a, b], second)(alpha, 0.8)
        except Exception as error:  # pytensor's own, of either version
            assert "NotDefined" in type(error).__name__
            continue
        assert np.isnan(value)


def test_the_slopes_under_jax_2426():
    # numpyro and blackjax take JAX's own derivatives of the value
    jax = pytest.importorskip("jax")
    pm = pytest.importorskip("pymc")
    from pymc.sampling.jax import get_jaxified_logp

    jax.config.update("jax_enable_x64", True)
    x = [9.72, 9.81, 9.9, 10.02, 10.1, 10.1, 9.7]
    c = [0, 0, 0, 0, 1, 1, -1]
    with pm.Model() as model:
        shape = pm.LogNormal("shape", np.log(1000), 1.5)
        mean = pm.LogNormal("mean", np.log(10), 1.0)
        term = log_likelihood(
            sp.Gamma, x=x, c=c, alpha=shape, beta=shape / mean
        )
        pm.Potential("lives", term)
    by_pytensor = model.logp_dlogp_function(ravel_inputs=True)
    by_pytensor.set_extra_values({})
    logp = get_jaxified_logp(model)
    by_jax = jax.jit(jax.value_and_grad(lambda q: logp([q[0], q[1]])))
    for shape in (4.0, 300.0, 2000.0, 20_000.0):
        for mean in (6.0, 10.0, 15.0):
            at = np.log([shape, mean])
            value, slopes = by_jax(at)
            right = by_pytensor(at)
            assert float(value) == pytest.approx(float(right[0]), rel=1e-9)
            np.testing.assert_allclose(slopes, right[1], rtol=1e-6)


def test_an_inverse_gaussian_far_below_its_mean_2426():
    x, mu, lam = pt.dscalars("x", "mu", "lam")
    value = FAMILIES["InverseGaussian"].log_ff(pt, x, mu, lam)
    found = pytensor.function(
        [x, mu, lam], [value, *pytensor.grad(value, [mu, lam])]
    )(0.01, 12.0, 20.0)
    np.testing.assert_allclose(
        found,
        [-1002.3607690440148, -0.1387732636006822, -49.94167645107257],
        rtol=1e-9,
    )


#: A life of about 10 in every family, and an age far below it.
OF_TEN = {
    "Weibull": ((10.0, 7.0), 0.01),
    "Exponential": ((0.1,), 1e-19),
    "LogNormal": ((2.3, 0.3), 0.01),
    "Gamma": ((4.0, 0.4), 1e-4),
    "LogLogistic": ((10.0, 7.0), 0.01),
    "Normal": ((10.0, 1.0), -8.0),
    "Gumbel": ((10.0, 1.0), -35.0),
    "Logistic": ((10.0, 1.0), -35.0),
    "Rayleigh": ((10.0,), 1e-9),
    "Gompertz": ((0.01, 0.5), 1e-18),
    "InverseGaussian": ((10.0, 40.0), 0.02),
    "BirnbaumSaunders": ((0.4, 10.0), 0.02),
}


@pytest.mark.parametrize("name", list(OF_TEN))
def test_every_family_has_its_slopes_under_jax_2434(name):
    # 1 - exp(d) with d next to 0 had a slope of NaN there
    jax = pytest.importorskip("jax")
    pytest.importorskip("pymc")
    from pymc.sampling.jax import get_jaxified_graph

    jax.config.update("jax_enable_x64", True)

    params, early = OF_TEN[name]
    x = pt.dscalar("x")
    given = [pt.dscalar(f"p{k}") for k in range(len(params))]
    family = FAMILIES[name]
    for of in (family.log_ff, family.log_sf):
        value = of(pt, x, *given)
        slopes = pytensor.function(
            [x, *given], pytensor.grad(value, given), on_unused_input="ignore"
        )
        try:
            graph = get_jaxified_graph([x, *given], [value])
        except NotImplementedError as error:  # (erfcx, on PyMC 5)
            pytest.skip(str(error))
        where = tuple(range(1, len(params) + 1))
        by_jax = jax.grad(lambda *v, g=graph: g(*v)[0], argnums=where)
        for age in (early, 9.0, 12.0):
            # (as arrays, as a model gives them: JAX lets a plain number
            # beside a constant in single precision become single too)
            at = [np.asarray(v, dtype=float) for v in (age, *params)]
            found = by_jax(*at)
            right = slopes(*at)
            np.testing.assert_allclose(found, right, rtol=1e-6, atol=1e-30)


LOG1MEXP = [
    (-1e-300, (-690.7755278982137, -9.999999999999999e299)),
    (-1e-20, (-46.051701859880914, -1e20)),
    (-1e-08, (-18.420680748952364, -99999999.5)),
    (-0.6931471805599452, (-0.6931471805599454, -1.0000000000000002)),
    (-0.6931471805599454, (-0.6931471805599452, -0.9999999999999998)),
    (-0.6, (-0.7958703683463196, -1.216369215160871)),
    (-0.8, (-0.5966176791889755, -0.8159662209160942)),
    (-30.0, (-9.357622968840613e-14, -9.357622968841051e-14)),
]


def test_log1mexp_next_to_0_2434():
    # against mpmath, at 50 digits: d = -H, the value and its slope in d
    from surpyval.pymc._logp import log1mexp

    d = pt.dscalar("d")
    value = log1mexp(pt, d)
    of = pytensor.function([d], [value, pytensor.grad(value, d)])
    for at, right in LOG1MEXP:
        np.testing.assert_allclose(of(at), right, rtol=1e-14)
    jax = pytest.importorskip("jax")
    pytest.importorskip("pymc")
    from pymc.sampling.jax import get_jaxified_graph

    jax.config.update("jax_enable_x64", True)
    graph = get_jaxified_graph([d], [value])
    by_jax = jax.value_and_grad(lambda v: graph(v)[0])
    for at, right in LOG1MEXP:
        found = by_jax(np.asarray(at, dtype=float))
        np.testing.assert_allclose(found, right, rtol=1e-14)


def test_an_inverse_gaussian_that_entered_late():
    # against 300 digits, down to a chance of exp(-546) to enter. With PyMC 5
    # it is by the family's own logs alone, which are exact so far out
    mu, lam = pt.dscalars("mu", "lam")
    term = log_likelihood(
        sp.InverseGaussian,
        x=[8.0, 9.0, 30.5],
        tl=[-INF, -INF, 30.0],
        **dict(zip(sp.InverseGaussian.parameter_names, (mu, lam))),
    )
    of = pytensor.function([mu, lam], [term, *pytensor.grad(term, [mu, lam])])
    for *at, right in [
        (
            12.0,
            20.0,
            [-7.807289873787831, -0.1956181774761674, 0.07061226757927623],
        ),
        (
            9.0,
            80.0,
            [-4.872788511573999, -0.27305649674299737, 0.020206577508182447],
        ),
        (
            3.0,
            400.0,
            [-168.52802096212113, 169.69853276060414, -0.41834361411850846],
        ),
    ]:
        np.testing.assert_allclose(of(*at), right, rtol=1e-8)


def test_a_generalized_gamma_sure_to_have_failed():
    # lives of about 5, and one that entered at 60 and was found failed at
    # 60.2: with sigma 0.002 its gamma variable is beyond a double (or, with
    # Q below 0, rounds to 0)
    x, c = [4.99, 5.0, 5.01], [0, 0, 1]
    names = sp.GeneralizedGamma.parameter_names
    given = [pt.dscalar(n) for n in names]
    by = dict(zip(names, given))
    without = log_likelihood(sp.GeneralizedGamma, x=x, c=c, **by)
    late = log_likelihood(
        sp.GeneralizedGamma,
        x=[*x, 60.2],
        c=[*c, -1],
        tl=[-INF] * 3 + [60.0],
        **by,
    )
    own = late - without
    of = pytensor.function(given, [own, *pytensor.grad(own, given)])
    for sigma in (0.01, 0.002):
        for Q in (0.5, 0.05):
            found = np.array(of(np.log(5.0), sigma, Q))
            np.testing.assert_allclose(found, 0.0, atol=1e-9)
        # S falls there as a power of the age, to 1 / (sigma abs(Q))
        Q = -0.5
        drop = -np.log(60.2 / 60.0) / (sigma * abs(Q))
        odds = np.exp(drop) / -np.expm1(drop)
        right = [
            np.log(-np.expm1(drop)),
            0.0,
            odds * drop / sigma,
            odds * drop / Q,
        ]
        found = np.array(of(np.log(5.0), sigma, Q))
        np.testing.assert_allclose(found, right, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("name", ["Gamma", "GeneralizedGamma"])
def test_the_second_derivatives_at_a_shape_that_is_a_number(name):
    # (in the other parameters: a running unit among failures, one far out
    # and, of the GeneralizedGamma, one by the expansion near Q = 0)
    dist = getattr(sp, name)
    if name == "Gamma":
        fixed, at = [{"alpha": 4.0}], np.array([0.8])
    else:
        fixed, at = [{"Q": 0.5}, {"Q": 0.05}], np.array([1.6, 0.3])
    x, c = [8.0, 9.0, 10.0, 14.0, 60.0], [0, 0, 0, 1, 1]
    for held in fixed:
        names = [p for p in dist.parameter_names if p not in held]
        free = [pt.dscalar(p) for p in names]
        term = log_likelihood(dist, x=x, c=c, **held, **dict(zip(names, free)))
        slopes = pytensor.grad(term, free)
        of = pytensor.function(free, slopes)
        second = pytensor.function(
            free, [pytensor.grad(s, p) for s in slopes for p in free]
        )

        def slope(v):
            return np.array([float(s) for s in of(*v)])

        right = [
            (
                slope(at - 2 * h)
                - 8 * slope(at - h)
                + 8 * slope(at + h)
                - slope(at + 2 * h)
            )
            / 12e-5
            for h in 1e-5 * np.eye(at.size)
        ]
        np.testing.assert_allclose(
            [float(v) for v in second(*at)], np.array(right).T.ravel(), 1e-6
        )
