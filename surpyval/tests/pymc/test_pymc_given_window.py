"""The pytensor likelihoods with a unit whose window has next to no chance:
the log survival to a late entry is in the unit's row and in its window, and
beside it the other rows were lost. A unit found failed after such an entry
says nothing, so the likelihood is that of the others."""

import numpy as np
import pytest

import surpyval as sp

pt = pytest.importorskip("pytensor.tensor")
pytensor = pytest.importorskip("pytensor")

from surpyval.pymc import (  # noqa: E402
    log_likelihood,
    mixture_log_likelihood,
)

INF = np.inf
X, C, N = [4.0, 5.0, 5.5, 6.0], [0, 0, 0, 1], [1, 2, 1, 3]
Z = [[0.0], [1.0], [1.0], [0.0]]


def with_late(entry):
    return dict(
        x=[*X, entry + 0.2],
        c=[*C, -1],
        n=[*N, 2],
        tl=[*[-INF] * 4, entry],
    )


def value_and_slopes(term, variables, at):
    out = [term, *pytensor.grad(term, variables)]
    got = pytensor.function(variables, out)(*at)
    return np.concatenate([np.ravel(v) for v in got])


@pytest.mark.parametrize("entry", [24.0, 60.0])
@pytest.mark.parametrize(
    "name, own",
    [
        ("Gumbel", (5.636, 0.792)),
        ("Gumbel", (5.0, 0.3)),
        ("Weibull", (5.0, 12.0)),
        ("Gompertz", (2.0, 1e-3)),
    ],
)
def test_a_unit_that_failed_after_a_late_entry(name, own, entry):
    dist = getattr(sp, name)
    names = dist.parameter_names
    if name == "Weibull" and entry == 24.0:
        entry = 40.0
    variables = [pt.dscalar(p) for p in names]
    params = dict(zip(names, variables))
    late = log_likelihood(dist, **with_late(entry), **params)
    others = log_likelihood(dist, x=X, c=C, n=N, **params)
    ours = value_and_slopes(late, variables, own)
    assert ours == pytest.approx(
        value_and_slopes(others, variables, own), rel=1e-12
    )
    data = sp.SurpyvalData(X, C, N)
    assert -ours[0] == pytest.approx(
        dist._neg_ll_func(data, *own, 0, 0, 1), rel=1e-12
    )


@pytest.mark.parametrize("kind", ["PH", "AFT"])
def test_regressions(kind):
    fitter = getattr(sp, kind)(sp.Gumbel if kind == "PH" else sp.Gompertz)
    names = fitter.dist.parameter_names
    variables = [pt.dscalar(p) for p in [*names, "coef_0"]]
    params = dict(zip([*names, "coef_0"], variables))
    own = (5.0, 0.4, 0.3) if kind == "PH" else (2.0, 1e-3, 0.3)
    late = log_likelihood(fitter, **with_late(60.0), Z=[*Z, [1.0]], **params)
    others = log_likelihood(fitter, x=X, c=C, n=N, Z=Z, **params)
    assert value_and_slopes(late, variables, own) == pytest.approx(
        value_and_slopes(others, variables, own), rel=1e-12
    )


@pytest.mark.parametrize("sigma", [(0.5, 0.9), (0.05, 0.5)])
def test_a_mixture(sigma):
    """The second sigmas put a component's survival to the entry at 0."""
    mu, s = pt.dvector("mu"), pt.dvector("sigma")
    model = dict(weights=np.array([0.4, 0.6]), mu=mu, sigma=s)
    late = mixture_log_likelihood(sp.Gumbel, **with_late(60.0), **model)
    others = mixture_log_likelihood(sp.Gumbel, x=X, c=C, n=N, **model)
    at = [np.array([4.0, 5.6]), np.array(sigma)]
    assert value_and_slopes(late, [mu, s], at) == pytest.approx(
        value_and_slopes(others, [mu, s], at), rel=1e-12
    )


def test_every_kind_of_row_and_both_ends():
    """Against the formulas with 60 digits. A normal life is the same read
    backwards, where the windows end long before the others failed."""
    mpmath = pytest.importorskip("mpmath")
    M = mpmath.mpf
    rows = [
        (4.0, 4.0, 0, 1, -INF, INF),
        (5.0, 5.0, 1, 2, -INF, INF),
        (31.02, 31.02, 0, 1, 31.0, INF),
        (31.0, 31.02, 2, 2, 31.0, INF),
        (31.02, 31.02, 1, 1, 31.0, INF),
        (31.03, 31.03, -1, 1, 31.0, 31.05),
        (31.01, 31.01, 1, 3, 31.0, 31.05),
    ]
    mu, sigma = 5.0, 0.15

    def survival(x):
        if np.isinf(x):
            return M(x < 0)
        return mpmath.erfc((M(x) - M(mu)) / M(sigma) / mpmath.sqrt(2)) / 2

    with mpmath.workdps(60):
        right = 0
        for low, high, c, n, tl, tr in rows:
            if c == 0:
                chance = mpmath.npdf(M(low), M(mu), M(sigma))
            else:
                opens, closes = tl if c == -1 else low, tr if c == 1 else high
                chance = survival(opens) - survival(closes)
            right += n * mpmath.log(chance / (survival(tl) - survival(tr)))
        right = float(right)
    low, high, c, n, tl, tr = (np.array(v) for v in zip(*rows))
    x = [[a, b] if k == 2 else a for a, b, k in zip(low, high, c)]
    back = [[-b, -a] if k == 2 else -a for a, b, k in zip(low, high, c)]
    turned = np.where(np.abs(c) == 1, -c, c)
    for data, centre in (
        (dict(x=x, c=c, n=n, tl=tl, tr=tr), mu),
        (dict(x=back, c=turned, n=n, tl=-tr, tr=-tl), -mu),
    ):
        term = log_likelihood(sp.Normal, mu=centre, sigma=sigma, **data)
        assert float(term.eval()) == pytest.approx(right, rel=1e-9)


FAR = dict(
    x=[4.0, 5.0, 5.5, 6.0, 24.2], c=[0, 0, 0, 1, -1], tl=[*[-INF] * 4, 24.0]
)


@pytest.mark.parametrize(
    "kind, name, own, right",
    [
        (
            "PH",
            "Gumbel",
            (5.0, 0.6, 0.3),
            (
                -9.9873807895922378,
                13.310873879261462,
                18.912295469053716,
                -7.4966728338264898,
            ),
        ),
        (
            "AFT",
            "Gumbel",
            (5.0, 0.6, 0.3),
            (
                -192.11512731255879,
                321.716268189428,
                1591.1293894596233,
                -2558.7408582708126,
            ),
        ),
        (
            "PH",
            "Gompertz",
            (1.2, 0.002, 0.3),
            (
                -6.2846913181458214,
                -11.216242894720314,
                -1170.4335114396228,
                -2.916524344944733,
            ),
        ),
    ],
)
def test_regressions_against_120_digits(kind, name, own, right):
    fitter = getattr(sp, kind)(getattr(sp, name))
    names = [*fitter.dist.parameter_names, "coef_0"]
    variables = [pt.dscalar(p) for p in names]
    term = log_likelihood(
        fitter,
        Z=[[0.0], [1.0], [0.0], [1.0], [0.5]],
        **FAR,
        **dict(zip(names, variables)),
    )
    assert value_and_slopes(term, variables, own) == pytest.approx(
        right, rel=1e-9
    )


def test_a_mixture_against_120_digits():
    x = [4.0, 4.2, 4.4, 5.0, 5.5, 6.0, 9.0, 9.5, 10.0, 10.4, 24.5]
    mu, sigma = pt.dvector("mu"), pt.dvector("sigma")
    term = mixture_log_likelihood(
        sp.Gumbel,
        x=x,
        c=[*[0] * 9, 1, -1],
        tl=[*[-INF] * 10, 24.0],
        weights=np.array([0.6, 0.4]),
        mu=mu,
        sigma=sigma,
    )
    at = [np.array([5.0, 10.0]), np.array([0.3, 0.2])]
    # (the slopes in both mu, then in both sigma)
    assert value_and_slopes(term, [mu, sigma], at) == pytest.approx(
        [
            -43.515091682742209,
            5.9301323504941939,
            22.43453805767105,
            34.623683022319715,
            189.3383360392392,
        ],
        rel=1e-9,
    )


def test_a_gompertz_with_windows_has_slopes_at_its_estimate():
    """A stand-in for a bound had an endless hazard there: they were nan."""
    data = dict(
        x=[4.0, 5.0, 5.5, 6.0], c=[0, 0, 0, 1], tl=[1.0, 2.0, 0.0, 3.0]
    )
    fitted = sp.Gompertz.fit(**data)
    names = sp.Gompertz.parameter_names
    variables = [pt.dscalar(p) for p in names]
    term = log_likelihood(sp.Gompertz, **data, **dict(zip(names, variables)))
    value, *slopes = value_and_slopes(term, variables, fitted.params)
    assert -value == pytest.approx(fitted.neg_ll(), rel=1e-10)
    assert slopes == pytest.approx([0.0, 0.0], abs=1e-2)


@pytest.mark.parametrize("ends", [False, True])
def test_a_mixture_with_windows_and_no_unit_far_out(ends):
    """No row is taken alone then, as in most data."""
    x, c = [4.0, 5.0, 5.5, 6.0, 7.0], [0, 0, 1, -1, 0]
    window = dict(tl=[1.0, 2.0, 0.5, 3.0, 1.0])
    if ends:
        window["tr"] = [9.0, 12.0, 20.0, 9.0, 30.0]
    weights = np.array([0.4, 0.6])
    alpha, beta = pt.dvector("alpha"), pt.dvector("beta")
    term = mixture_log_likelihood(
        sp.Weibull, x=x, c=c, weights=weights, alpha=alpha, beta=beta, **window
    )
    own = np.array([[5.0, 2.0], [8.0, 3.0]])
    value, *slopes = value_and_slopes(term, [alpha, beta], list(own.T))

    def by_hand(alpha, beta):
        def alive(t):
            return weights @ np.exp(-((t / alpha) ** beta))

        def density(t):
            rate = beta / alpha * (t / alpha) ** (beta - 1)
            return weights @ (rate * np.exp(-((t / alpha) ** beta)))

        total = 0.0
        for i, (age, flag) in enumerate(zip(x, c)):
            since = window["tl"][i]
            until = alive(window["tr"][i]) if ends else 0.0
            chance = {
                0: lambda: density(age),
                1: lambda: alive(age) - until,
                -1: lambda: alive(since) - alive(age),
            }[flag]()
            total += np.log(chance / (alive(since) - until))
        return total

    assert value == pytest.approx(by_hand(*own.T), rel=1e-10)
    step = 1e-6
    for j, slope in enumerate(slopes):
        moved = np.zeros(4)
        moved[j] = step
        moved = moved.reshape(2, 2)
        rise = by_hand(*(own.T + moved)) - by_hand(*(own.T - moved))
        assert slope == pytest.approx(rise / (2 * step), rel=1e-6, abs=1e-7)


@pytest.mark.parametrize("entry", [24.0, 60.0])
def test_without_a_c_compiler(entry):
    """There pytensor 2 works ``~True`` out to -2, which counts as true: the
    row was taken given its window and as before too, and the sum was 0."""
    mode = pytensor.compile.mode.Mode(linker="py")
    variables, own = [pt.dscalar("mu"), pt.dscalar("sigma")], (5.636, 0.792)
    params = dict(zip(["mu", "sigma"], variables))
    late = log_likelihood(sp.Gumbel, **with_late(entry), **params)
    others = log_likelihood(sp.Gumbel, x=X, c=C, n=N, **params)
    ours, theirs = (
        pytensor.function(variables, term, mode=mode)(*own)
        for term in (late, others)
    )
    assert ours == pytest.approx(theirs, rel=1e-12)


def truncated_terms():
    """A term with a late unit and one with none, and a mixture with one:
    each with its variables and where to work it out."""
    names = ["mu", "sigma"]
    one = [pt.dscalar(p) for p in names]
    ends = dict(tl=[1.0, 2.0, -INF, 3.0], tr=[9.0, INF, 20.0, 15.0])
    two = [pt.dvector(p) for p in names]
    return [
        (log_likelihood(sp.Gumbel, **arrays, **dict(zip(names, one))), one, at)
        for arrays, at in (
            (with_late(60.0), (5.636, 0.792)),
            (dict(x=X, c=C, n=N, **ends), (5.636, 0.792)),
        )
    ] + [
        (
            mixture_log_likelihood(
                sp.Gumbel,
                **with_late(60.0),
                weights=np.array([0.4, 0.6]),
                **dict(zip(names, two)),
            ),
            two,
            (np.array([4.0, 5.6]), np.array([0.5, 0.79])),
        )
    ]


@pytest.mark.parametrize("which", [0, 1, 2])
def test_a_graph_for_jax_has_no_size_that_depends_on_values(which):
    """JAX compiles none (``pm.sample(nuts_sampler="numpyro")``). What it is
    handed gives the same numbers here."""
    from pytensor.graph.fg import FunctionGraph
    from pytensor.tensor.basic import Nonzero

    term, variables, at = truncated_terms()[which]
    outputs = [term, *pytensor.grad(term, variables)]
    graph = FunctionGraph(variables, outputs, clone=True)
    pytensor.compile.mode.JAX.optimizer.rewrite(graph)
    assert not any(isinstance(n.op, Nonzero) for n in graph.apply_nodes)
    got = pytensor.function(graph.inputs, graph.outputs)(*at)
    assert np.concatenate([np.ravel(v) for v in got]) == pytest.approx(
        value_and_slopes(term, variables, at), rel=1e-12
    )


@pytest.mark.parametrize("which", [0, 1, 2])
def test_with_jax(which):
    """The value and JAX's own slopes of it, which are those that numpyro
    takes (pytensor 2 has slopes of a mixture that JAX does not compile)."""
    jax = pytest.importorskip("jax")
    graphs = pytest.importorskip("pymc.sampling.jax")
    term, variables, at = truncated_terms()[which]
    logp = graphs.get_jaxified_graph(inputs=variables, outputs=[term])
    slopes = tuple(range(len(at)))
    value, slope = jax.jit(
        jax.value_and_grad(lambda *v: logp(*v)[0], argnums=slopes)
    )(*at)
    got = np.concatenate([np.ravel(v) for v in (value, *slope)])
    assert got == pytest.approx(
        value_and_slopes(term, variables, at), rel=1e-10
    )
