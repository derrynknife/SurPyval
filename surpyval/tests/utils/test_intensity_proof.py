"""The proof that a Crow-AMSAA, Duane or Cox-Lewis intensity, plain or
proportional, is at the maximum of its likelihood
(``utils.intensity_proof``)."""

import warnings

import autograd.numpy as anp
import numpy as np
import pytest
from autograd import grad, hessian
from scipy.optimize import minimize

from surpyval.recurrent import (
    CoxLewis,
    CrowAMSAA,
    Duane,
    GoelOkumoto,
    ProportionalIntensityHPP,
    ProportionalIntensityNHPP,
)
from surpyval.recurrent.parametric.nhpp_fitter import nhpp_log_likelihood
from surpyval.utils.intensity_proof import (
    _derivatives,
    _tail_integrals,
    _windows_of,
    prove_intensity,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.recurrent_utils import handle_xicn

mp = pytest.importorskip("mpmath")

PROCESSES = {"CrowAMSAA": CrowAMSAA, "Duane": Duane, "CoxLewis": CoxLewis}


def _systems(rng, m, late=False):
    """``m`` systems, each watched from its own age to its own end, with
    their events at whole ages."""
    out = []
    for i in range(m):
        end = float(rng.integers(20, 60))
        entry = float(rng.integers(1, 6)) if late else 0.0
        n = rng.poisson(4) + 1
        events = np.sort(rng.integers(int(entry) + 1, int(end), n))
        out.append((events.astype(float), entry, end, float(i % 2)))
    return out


def _rows(systems):
    x, i, c, tl, z = [], [], [], [], []
    for k, (events, entry, end, group) in enumerate(systems):
        n = len(events)
        x += [*events, end]
        i += [k] * (n + 1)
        c += [0] * n + [1]
        tl += [entry] * (n + 1)
        z += [[group]] * (n + 1)
    return {"x": x, "i": i, "c": c, "tl": tl}, np.array(z)


def _data(rows, Z=None):
    """The rows as the fitters hold them."""
    return handle_xicn(Z=Z, **{"n": None, "tl": None, **rows})


def _log_likelihood(name, p, systems, coef=0.0):
    out = 0.0
    for events, entry, end, group in systems:
        if name == "CrowAMSAA":
            log_rate = np.log(p[1]) - p[1] * np.log(p[0])
            log_rate = log_rate + (p[1] - 1) * np.log(events)
            watched = (end / p[0]) ** p[1] - (entry / p[0]) ** p[1]
        elif name == "Duane":
            log_rate = np.log(p[0] * p[1]) + (p[0] - 1) * np.log(events)
            watched = p[1] * (end ** p[0] - entry ** p[0])
        else:
            log_rate = p[0] + p[1] * events
            watched = np.exp(p[0]) * (
                np.exp(p[1] * end) - np.exp(p[1] * entry)
            )
            watched = watched / p[1]
        out += np.sum(log_rate + coef * group)
        out -= np.exp(coef * group) * watched
    return float(out)


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("name", PROCESSES)
def test_no_search_goes_above_the_ceiling(name, late):
    rng = np.random.default_rng([31, late, list(PROCESSES).index(name)])
    for _ in range(6):
        systems = _systems(rng, 3, late)
        rows, _ = _rows(systems)
        if not late:
            del rows["tl"]
        m = PROCESSES[name].fit(**rows)
        params, gap = prove_intensity(PROCESSES[name], _data(rows), m.params)
        assert gap is not None and 0 <= gap <= PROVEN_WITHIN
        assert params == pytest.approx(m.params, rel=1e-3)
        here = _log_likelihood(name, params, systems)
        with np.errstate(all="ignore"):
            found = minimize(
                lambda p: -_log_likelihood(name, p, systems),
                params * [1.1, 0.95],
                method="Nelder-Mead",
                options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 2000},
            )
        assert -found.fun <= here + gap + 1e-9


@pytest.mark.parametrize("name", PROCESSES)
def test_a_proportional_intensity_is_proven(name):
    """With a system watched from age 0 and a shape below 1 too, where
    autograd has no slope of the intensity at 0."""
    rng = np.random.default_rng([32, list(PROCESSES).index(name)])
    for _ in range(3):
        systems = _systems(rng, 6)
        rows, Z = _rows(systems)
        dist = PROCESSES[name]
        m = ProportionalIntensityNHPP.fit(
            rows["x"], Z, i=rows["i"], c=rows["c"], baseline=dist
        )
        full = np.r_[m.params, m.coeffs]
        data = _data(rows, Z)
        full, gap = prove_intensity(dist, data, full, data.Z)
        assert gap is not None and 0 <= gap <= PROVEN_WITHIN
        here = _log_likelihood(name, full[:2], systems, full[2])
        for _ in range(20):
            other = full * (1 + rng.normal(size=3) * rng.choice([1e-4, 0.05]))
            there = _log_likelihood(name, other[:2], systems, other[2])
            assert there <= here + gap + 1e-9


def test_a_poor_start_is_taken_to_the_maximum():
    systems = _systems(np.random.default_rng(7), 3)
    rows, _ = _rows(systems)
    m = CrowAMSAA.fit(**rows)
    params, gap = prove_intensity(
        CrowAMSAA, _data(rows), m.params * [2.0, 1.5]
    )
    assert gap <= PROVEN_WITHIN
    assert params == pytest.approx(m.params, rel=1e-4)


def test_a_coefficient_that_is_held_stays():
    """An aliased one, at 0."""
    systems = _systems(np.random.default_rng(3), 6)
    rows, Z = _rows(systems)
    m = ProportionalIntensityNHPP.fit(
        rows["x"], Z, i=rows["i"], c=rows["c"], baseline=Duane
    )
    data = _data(rows, Z)
    twice = np.c_[data.Z, data.Z]
    start = np.r_[m.params, m.coeffs, 0.0]
    params, gap = prove_intensity(Duane, data, start, twice, held=[3])
    assert gap <= PROVEN_WITHIN
    assert params[3] == 0.0
    assert params[:3] == pytest.approx(start[:3], rel=1e-3)
    # (free, the two columns have no single maximum)
    assert prove_intensity(Duane, data, start, twice)[1] is None


def test_there_is_no_proof_without_a_maximum():
    x = [3.0, 9.0, 20.0, 5.0, 14.0, 20.0, 20.0, 20.0]
    i = [0, 0, 0, 1, 1, 1, 2, 3]
    c = [0, 0, 1, 0, 0, 1, 1, 1]
    Z = np.array([0, 0, 0, 0, 0, 0, 1, 1.0]).reshape(-1, 1)
    # The items with Z = 1 have no event: their coefficient runs off
    with pytest.raises(NoFiniteMaximumError, match="separates the events"):
        ProportionalIntensityNHPP.fit(x, Z, i=i, c=c, baseline=CrowAMSAA)
    rest = CrowAMSAA.fit(x[:6], i[:6], c[:6])
    data = _data({"x": x, "i": i, "c": c}, Z)
    for coefficient in (-1.0, -10.0, -30.0):
        full = np.r_[rest.params, coefficient]
        _, gap = prove_intensity(CrowAMSAA, data, full, data.Z)
        assert gap is None
    # Every event at the last age: the shape runs off
    late = _data({"x": [30.0, 30.0], "i": [0, 1], "c": [0, 0]})
    assert prove_intensity(CrowAMSAA, late, [20.0, 3.0])[1] is None


def test_nothing_is_said_of_counts_and_of_other_intensities():
    """A count over an interval adds the log of an integral, which is not
    concave; nor is a Goel-Okumoto intensity listed."""
    events = {"x": [1.0, 2, 4, 7, 15, 40], "i": [1] * 6, "c": [0] * 5 + [1]}
    assert prove_intensity(GoelOkumoto, _data(events), [5.0, 0.1]) is None
    windows = np.array([[0.0, 10.0], [10.0, 20.0], [20.0, 30.0]])
    counts = {"x": windows, "i": [1] * 3, "c": [2] * 3, "n": [5, 3, 2]}
    assert prove_intensity(CrowAMSAA, _data(counts), [5.0, 1.0]) is None


# -- the slopes, written out --------------------------------------------------


@pytest.mark.parametrize("b", [0.0, 1e-9, 1e-3, 0.1, 0.9, 3.0, 40.0])
def test_the_integrals_are_theirs_to_the_last_digits(b):
    widths = np.array([0.0, 1e-8, 0.3, 1.0, 1.2, 25.0, np.inf])
    if b == 0:
        widths = widths[:-1]
    found = _tail_integrals(b, widths)
    with mp.workdps(40):
        for k, width in enumerate(widths):
            for power in range(3):
                end = mp.inf if np.isinf(width) else mp.mpf(float(width))
                rate = mp.mpf(b)
                if b == 0:
                    true = end ** (power + 1) / (power + 1)
                else:
                    true = mp.gammainc(power + 1, 0, rate * end)
                    true /= rate ** (power + 1)
                assert float(found[power][k]) == pytest.approx(
                    float(true), rel=1e-13
                )


@pytest.mark.parametrize("name", ["CrowAMSAA", "CoxLewis"])
def test_the_derivatives_are_those_of_the_likelihood(name):
    """Against autograd's of the likelihood that the fits maximise, for
    systems that all entered late (autograd has none at age 0)."""
    dist = PROCESSES[name]
    powers = name == "CrowAMSAA"
    rng = np.random.default_rng([20261225, 91])
    rows, Z = _rows(_systems(rng, 4, late=True))
    Z = np.c_[Z, rng.normal(size=4)[np.array(rows["i"])]]
    data = _data(rows, Z)
    split = data.split_for_nhpp_likelihood()
    eta_rows = {"o": Z[split["mask_o"]], "right": Z[split["mask_right"]]}
    none = np.zeros((0, 2))
    eta_rows |= dict.fromkeys(("left", "i", "sel", "gap"), none)

    def by_hand(t):
        a, b = t[0], t[1]
        if powers:
            p = (anp.exp((anp.log(b) - a) / b), b)
        else:
            p = (a, b)
        return nhpp_log_likelihood(
            lambda x: dist.cif(x, *p),
            lambda x: dist.log_iif(x, *p),
            split,
            {key: anp.dot(z, t[2:]) for key, z in eta_rows.items()},
        )

    at = _derivatives(_windows_of(data, Z), powers)
    for t in ([-3.0, 1.4, 0.3, -0.2], [-2.0, 0.4 if powers else -0.1, 0, 1]):
        t = np.array(t, dtype=float)
        value, slope, minus = at(t)
        other = at(t + 0.01)[0]
        assert slope == pytest.approx(grad(by_hand)(t), rel=1e-9)
        assert minus == pytest.approx(-hessian(by_hand)(t), rel=1e-8)
        assert other - value == pytest.approx(
            float(by_hand(t + 0.01) - by_hand(t)), rel=1e-7
        )


# -- a constant rate, covariates that change, and the fits themselves ---------


def _poisson(rows, coefs):
    """The log-likelihood of counts over windows, less its constant."""
    start, end, count, z = rows
    mean = np.exp(coefs[0] + z * coefs[1]) * (end - start)
    return float(np.sum(count * np.log(mean) - mean))


def test_a_constant_rate_is_proven_with_counts_too():
    for seed in range(10):
        rng = np.random.default_rng([20261225, 92, seed])
        end = np.cumsum(rng.uniform(1, 9, (6, 3)), axis=1)
        start = np.c_[np.zeros(6), end[:, :-1]]
        z = np.repeat([0.0, 1.0], 3)
        count = rng.poisson(0.4 * np.exp(0.6 * z)[:, None] * (end - start))
        assert count[:3].sum() and count[3:].sum()
        rows = (
            start.ravel(),
            end.ravel(),
            count.ravel(),
            np.repeat(z, 3),
        )
        model = ProportionalIntensityHPP.fit(
            np.column_stack(rows[:2]),
            rows[3][:, None],
            i=np.repeat(range(6), 3),
            c=np.full(18, 2),
            n=rows[2],
        )
        assert model.maximum == "verified"
        assert 0 <= model.maximum_gap <= PROVEN_WITHIN
        # (two groups: each rate is its count over its time)
        best = [
            np.log(count[a:b].sum() / (end - start)[a:b].sum())
            for a, b in ((0, 3), (3, 6))
        ]
        best = np.array([best[0], best[1] - best[0]])
        fitted = np.r_[np.log(model.params), model.coeffs]
        short = _poisson(rows, best) - _poisson(rows, fitted)
        assert -1e-12 < short <= model.maximum_gap


@pytest.mark.parametrize("name", [*PROCESSES, "constant"])
def test_covariates_that_change_with_time_are_proven(name):
    """A load that is raised half way through each system's record, in rows
    of its own; the same rows cut in two are the same proof."""
    rng = np.random.default_rng([20261225, 93])
    i, xl, xr, c, z = [], [], [], [], []
    for k in range(8):
        turn, end = rng.uniform(8, 12), rng.uniform(20, 30)
        times = np.sort(rng.uniform(0, end, rng.poisson(6) + 1))
        ends = np.unique(np.r_[times, turn, end])
        begins = np.r_[0.0, ends[:-1]]
        i += [k] * ends.size
        xl, xr = [*xl, *begins], [*xr, *ends]
        c += [int(t not in times) for t in ends]
        z += [float(b >= turn) for b in begins]
    if name == "constant":
        fit = ProportionalIntensityHPP.fit_tvc
        options = {}
    else:
        fit = ProportionalIntensityNHPP.fit_tvc
        options = {"baseline": PROCESSES[name]}
    model = fit(i, xl, xr, c, np.c_[z], **options)
    assert model.maximum == "verified"
    assert 0 <= model.maximum_gap <= PROVEN_WITHIN
    cut = [(a + b) / 2 for a, b in zip(xl, xr)]
    twice = fit(
        [*i, *i],
        [*xl, *cut],
        [*cut, *xr],
        [1] * len(c) + c,
        np.c_[[*z, *z]],
        **options,
    )
    assert twice.maximum == "verified"
    full, again = (np.r_[m.params, m.coeffs] for m in (model, twice))
    assert again == pytest.approx(full, rel=1e-3)
    assert twice.neg_ll() == pytest.approx(model.neg_ll(), abs=3e-6)


@pytest.mark.parametrize("name", PROCESSES)
def test_the_fits_say_so_and_warn_of_nothing(name):
    """Late starts too, and events counted over intervals (by the ceiling
    over every shape, ``_growth_proof``); items that are in the data because
    they failed have no proof."""
    rng = np.random.default_rng([20261225, 94, list(PROCESSES).index(name)])
    dist = PROCESSES[name]
    for late in (False, True):
        rows, Z = _rows(_systems(rng, 6, late))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            plain = dist.fit(**rows)
            both = ProportionalIntensityNHPP.fit(Z=Z, baseline=dist, **rows)
        for model in (plain, both):
            assert model.maximum == "verified"
            assert 0 <= model.maximum_gap <= PROVEN_WITHIN
    windows = np.array([[0.0, 10], [10, 20], [20, 30], [0, 10], [10, 25]])
    counted = dist.fit(
        windows, i=[1] * 3 + [2] * 2, c=[2] * 5, n=[2, 3, 5, 1, 4]
    )
    assert counted.maximum == "verified"
    assert 0 <= counted.maximum_gap <= PROVEN_WITHIN
    x, i = rows["x"], rows["i"]
    chosen = dist.fit(x, i=i, c=rows["c"], tr=np.full(len(x), 80.0))
    assert (chosen.maximum, chosen.maximum_gap) == ("not proven", None)


def test_a_proof_is_of_the_parameters_that_the_model_holds():
    """Two hours' failures late in 8,760: Duane's ``b`` is 8760 to the power
    of -82.9, 1e-327, which is 0 in floating point. The fit took 1e-12 for
    it, and kept the word of the point that was proven."""
    with pytest.warns(UserWarning, match="fit CrowAMSAA instead"):
        model = Duane.fit([8655, 8760], c=[0, 1])
    assert (model.maximum, model.maximum_gap) == ("unverified", None)
    assert np.isfinite(model.neg_ll())
    same = CrowAMSAA.fit([8655, 8760], c=[0, 1])
    assert same.maximum == "verified"
    assert same.params[1] == pytest.approx(1 / np.log(8760 / 8655))


@pytest.mark.filterwarnings("ignore:.*did not reach a verified maximum")
def test_a_proven_duane_is_as_good_as_the_same_law():
    """Events that come late, to different degrees: where the fit is called
    verified its own likelihood is Crow-AMSAA's, which holds the same law
    with an age for its scale."""
    words = set()
    for seed in range(40):
        r = np.random.default_rng([83, seed])
        end = 10 ** r.uniform(1, 4.5)
        early = r.random(3) * 10 ** r.uniform(-3, -0.5)
        x = np.r_[np.sort(end * (1 - early)), end]
        model = Duane.fit(x, c=[0, 0, 0, 1])
        words.add(model.maximum)
        if model.maximum == "verified":
            best = CrowAMSAA.fit(x, c=[0, 0, 0, 1]).neg_ll()
            assert model.neg_ll() == pytest.approx(best, abs=2e-6)
            assert np.isfinite(model.cif(end))
    assert words == {"verified", "unverified"}


def test_a_proportional_intensity_is_proven_at_its_own_parameters():
    x = [8655, 8700, 8760, 8600, 8760, 8760]
    data = dict(i=[1, 1, 1, 2, 2, 3], c=[0, 0, 1, 0, 1, 1])
    Z = np.array([[0.0], [0], [0], [1], [1], [0]])
    with pytest.warns(UserWarning, match="fit CrowAMSAA instead"):
        model = ProportionalIntensityNHPP.fit(x, Z, baseline=Duane, **data)
    assert (model.maximum, model.maximum_gap) == ("unverified", None)
    same = ProportionalIntensityNHPP.fit(x, Z, baseline=CrowAMSAA, **data)
    assert same.maximum == "verified"
